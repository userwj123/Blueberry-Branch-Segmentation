"""Compare fruit guidance and topology on the annotated pixels of held-out videos."""
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large

from topology import topology_loss

SIZE = (384, 288)
BATCH_SIZE = 2
EVAL_BATCH_SIZE = 1
DEVICE = os.environ.get('BRANCH_DEVICE', 'cuda')


def prepare():
    rows = json.loads(Path('manifest_portable.json').read_text())
    groups = {}
    buckets = {split: [] for split in ('train', 'val', 'test')}
    for row in rows:
        split = row['split']
        for key in (row['video'], row['pixel_sha256']):
            assert groups.setdefault(key, split) == split
        img = cv2.imread(str(Path('data') / row['image']))
        assert img is not None
        img = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), SIZE)
        masks = np.zeros((2, SIZE[1], SIZE[0]), np.uint8)
        for line in (Path('data') / row['label']).read_text(encoding='utf-8-sig').splitlines():
            if not line.strip():
                continue
            category, *coords = line.split()
            points = np.array(coords, dtype=float).reshape(-1, 2)
            assert int(category) in (0, 1) and len(points) >= 3
            assert np.isfinite(points).all() and ((points >= 0) & (points <= 1)).all()
            points = (points * (np.array(SIZE) - 1)).round().astype(np.int32)
            cv2.fillPoly(masks[int(category)], [points], 1)
        fruit_interior = cv2.erode(masks[1], np.ones((3, 3), np.uint8)).astype(bool)
        branch = np.full(masks[0].shape, 255, dtype=np.uint8)
        branch[fruit_interior] = 0
        branch[masks[0].astype(bool)] = 1
        # No branch polygon is an unknown label for this task.
        if not masks[0].any():
            branch.fill(255)
        buckets[split].append((img.transpose(2, 0, 1), masks[1], branch))
    return {k: TensorDataset(*(torch.from_numpy(np.stack(c)) for c in zip(*v))) for k, v in buckets.items()}


def model():
    net = deeplabv3_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=2)
    weight = Path(os.environ['BRANCH_WEIGHTS'])
    if not weight.is_file():
        raise FileNotFoundError(weight)
    if weight.exists():
        source = torch.load(weight, map_location='cpu', weights_only=True)
        net.load_state_dict({k:v for k,v in source.items() if k in net.state_dict() and v.shape == net.state_dict()[k].shape}, strict=False)
    return net.to(DEVICE)


def inputs(images, fruit_model=None):
    rgb = images.to(DEVICE).float() / 255
    if fruit_model is None:
        return rgb
    with torch.no_grad():
        hint = fruit_model(rgb)['out'].softmax(1)[:, 1:2]
    return rgb * (1 + hint)


def evaluate(net, dataset, fruit_model, target_index):
    net.eval()
    counts = np.zeros(3, dtype=np.int64)
    with torch.inference_mode():
        for batch in DataLoader(dataset, batch_size=EVAL_BATCH_SIZE):
            x = inputs(batch[0], fruit_model)
            prediction = net(x)['out'].argmax(1)
            target = batch[target_index].to(DEVICE)
            counts += [( (prediction == 1) & (target == 1)).sum().item(),
                       ((prediction == 1) & (target == 0)).sum().item(),
                       ((prediction == 0) & (target == 1)).sum().item()]
    tp, fp, fn = map(int, counts)
    return dict(tp=tp, fp=fp, fn=fn, iou=tp/max(1,tp+fp+fn), dice=2*tp/max(1,2*tp+fp+fn))


def train(name, data, epochs, fruit_model=None, topology=False, target_index=2, pilot=False):
    torch.manual_seed(42)
    run = Path('runs') / name
    run.mkdir(parents=True, exist_ok=False)
    net = model()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0003)
    train_data = data['train']
    if pilot:
        train_data = torch.utils.data.Subset(train_data, range(8))
    best = -1.
    with (run / 'epochs.jsonl').open('w') as log:
        for epoch in range(epochs):
            start = time.monotonic()
            net.train()
            for module in net.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
            losses = []
            for batch in DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True):
                target = batch[target_index].to(DEVICE).long()
                valid = target != 255
                if not valid.any():
                    continue
                optimizer.zero_grad()
                logits = net(inputs(batch[0], fruit_model))['out']
                truth = target == 1
                prob = logits.softmax(1)[:, 1]
                # Balance the confirmed classes within each batch.
                weights = torch.stack([truth.sum(), (target == 0).sum()]).clamp_min(1).float()
                weights = weights / weights.sum()
                loss = nn.functional.cross_entropy(logits, target, weight=weights, ignore_index=255)
                if topology:
                    loss = loss + .25 * topology_loss(prob, target, 'skeleton_recall')
                assert torch.isfinite(loss).item()
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            assert losses, f'{name}: no supervised batches'
            val = evaluate(net, data['val'], fruit_model, target_index)
            row = dict(epoch=epoch+1, seconds=round(time.monotonic()-start, 2), loss=float(np.mean(losses)), validation=val)
            print(name, json.dumps(row), flush=True)
            log.write(json.dumps(row)+'\n')
            log.flush()
            if val['dice'] > best:
                best = val['dice']
                torch.save(net.state_dict(), run / 'best.pt')
    net.load_state_dict(torch.load(run/'best.pt', weights_only=True))
    net.eval()
    return net


if __name__ == '__main__':
    torch.set_num_threads(4)
    assert DEVICE == 'cpu' or torch.cuda.is_available()
    print('Device', DEVICE, flush=True)
    data = prepare()
    print('Prepared', {k: len(v) for k,v in data.items()}, flush=True)
    train('pilot', data, 1, pilot=True)
    baseline = train('rgb', data, 20)
    fruit = train('fruit', data, 20, target_index=1)
    results = {'scope':'Annotated branch and confirmed fruit interior pixels only'}
    results['rgb'] = evaluate(baseline, data['test'], None, 2)
    for name, hint, structure in [
        ('rgb_topology', None, True),
        ('fruit_guided', fruit, False),
        ('fruit_guided_topology', fruit, True),
    ]:
        net = train(name, data, 20, fruit_model=hint, topology=structure)
        results[name] = evaluate(net, data['test'], hint, 2)
        Path('runs/comparison.json').write_text(json.dumps(results, indent=2))
    print('Chain complete', json.dumps(results), flush=True)
