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


def prepare(local=False):
    rows = json.loads(Path('manifest_portable.json').read_text())
    groups = {}
    buckets = {split: [] for split in ('train', 'val', 'test')}
    for row in rows:
        split = row['split']
        for key in (row['video'], row['pixel_sha256']):
            assert groups.setdefault(key, split) == split
        if split == 'test':
            continue
        size = SIZE if split == 'train' else (384,288)
        img = cv2.imread(str(Path('data') / row['image']))
        assert img is not None
        img = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), size)
        masks = np.zeros((2, size[1], size[0]), np.uint8)
        for line in (Path('data') / row['label']).read_text(encoding='utf-8-sig').splitlines():
            if not line.strip():
                continue
            category, *coords = line.split()
            points = np.array(coords, dtype=float).reshape(-1, 2)
            assert int(category) in (0, 1) and len(points) >= 3
            assert np.isfinite(points).all() and ((points >= 0) & (points <= 1)).all()
            points = (points * (np.array(size) - 1)).round().astype(np.int32)
            cv2.fillPoly(masks[int(category)], [points], 1)
        fruit_interior = cv2.erode(masks[1], np.ones((3, 3), np.uint8)).astype(bool)
        branch = np.full(masks[0].shape, 255, dtype=np.uint8)
        if local and split == 'train' and masks[0].any():
            distance = cv2.distanceTransform(1-masks[0], cv2.DIST_L2, 5)
            radius = size[0]/384
            # Only training receives weak negatives in a ring around visible labels.
            branch[(distance >= 4*radius) & (distance <= 12*radius)] = 0
        branch[fruit_interior] = 0
        branch[masks[0].astype(bool)] = 1
        # No branch polygon is an unknown label for this task.
        if not masks[0].any():
            branch.fill(255)
        buckets[split].append((img.transpose(2, 0, 1), masks[1], branch))
    return {k: TensorDataset(*(torch.from_numpy(np.stack(c)) for c in zip(*v))) for k, v in buckets.items() if v}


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
    torch.manual_seed(seed)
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
                # Soft area prior on annotated frames. Unknown pixels retain ignore labels.
                active = truth.flatten(1).any(1)
                fraction = prob[active].flatten(1).mean(1)
                loss = loss + 8.0 * (fraction - 0.03).relu().mean()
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
            if epoch == epochs-1:
                best = val['dice']
                torch.save(net.state_dict(), run / 'best.pt')
    net.load_state_dict(torch.load(run/'best.pt', weights_only=True))
    net.eval()
    return net




if __name__ == '__main__':
    from rank_validation import evaluate as rank, load
    seed = int(os.environ['TRIAL_SEED'])
    torch.set_num_threads(4)
    fruit = load(Path('../low_memory_01/runs/fruit/best.pt'))
    report = {}
    for width, local in [(640,False)]:
        SIZE = (width, width*3//4)
        data = prepare(local)
        for prefix,hint in [('guided',fruit),('rgb',None)]:
            name=f'{prefix}_{width}_seed{seed}'
            print('Starting',name,flush=True)
            train(name,data,20,fruit_model=hint)
            report[name]=rank(Path('runs')/name/'best.pt',data['val'],hint)
            Path(f'validation_{seed}.json').write_text(json.dumps(report,indent=2))
            print(name,report[name],flush=True)
        del data
