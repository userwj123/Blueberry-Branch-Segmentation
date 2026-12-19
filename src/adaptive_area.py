"""Training-only fruit-conditioned area prior, paired with a fixed-budget control."""
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from scipy.stats import spearmanr
from area_trial import prepare
from unet_control import SmallUNet

torch.set_num_threads(4)
start = time.monotonic()
deadline = start + 7.8 * 3600


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def area_prior(dataset):
    rows = [r for r in json.loads(Path('manifest_portable.json').read_text()) if r['split']=='train']
    features = []
    for row, (_, fruit, _) in zip(rows, dataset):
        y,x = np.where(fruit.numpy())
        spread = np.hypot(x.std()/384, y.std()/288) if len(x) else 0
        features.append([np.log1p(row['fruits']), np.log1p(len(x)), spread])
    areas = (dataset.tensors[2].numpy()==1).mean(axis=(1,2))
    active = areas>0
    X = np.array(features)
    predictions = np.zeros(len(rows))
    video = np.array([r['video'] for r in rows])
    for v in np.unique(video):
        train = active & (video != v)
        target = active & (video == v)
        z = (X-X[train].mean(0))/np.maximum(X[train].std(0),1e-6)
        y = np.log(areas[train])
        beta = np.linalg.solve(z[train].T @ z[train]+10*np.eye(3),z[train].T @ (y-y.mean()))
        predictions[target] = y.mean()+z[target]@beta
    centered = predictions[active]-predictions[active].mean()
    # Bound the modulation and retain the same mean penalty threshold.
    delta = np.tanh(centered)
    prior = np.full(len(rows),.03)
    prior[active] += .0075*(delta-delta.mean())
    assert active.sum()==213 and np.isclose(prior[active].mean(),.03)
    audit = dict(frames=int(active.sum()),spearman=float(spearmanr(areas[active],predictions[active]).statistic),
                 minimum=float(prior[active].min()),maximum=float(prior[active].max()),mean=float(prior[active].mean()))
    save(Path('prior.json'),audit)
    print(audit,flush=True)
    return torch.tensor(prior,dtype=torch.float32)


@torch.inference_mode()
def evaluate(net,dataset):
    net.eval()
    total = selected = matched = pixels = frames = 0
    hits = {5:0,10:0}
    for i,(im,_,target) in enumerate(dataset):
        truth = target.numpy().ravel()==1
        if not truth.any():
            continue
        score = net(im[None].float()/255)['out'].softmax(1)[0,1].numpy().ravel()
        assert np.isfinite(score).all()
        order = np.random.default_rng(42+i).permutation(len(score))
        order = order[np.argsort(-score[order],kind='stable')]
        for budget in hits:
            hits[budget] += int(truth[order[:round(len(score)*budget/100)]].sum())
        total += int(truth.sum())
        selected += int((score>.5).sum())
        matched += int(((score>.5)&truth).sum())
        pixels += len(score)
        frames += 1
    return dict(frames=frames, positive_pixels=total, predicted_area=selected/pixels,
                polygon_dice=2*matched/(selected+total),recall_top5=hits[5]/total,recall_top10=hits[10]/total)


def train(seed,mode,prior,data):
    torch.manual_seed(seed)
    model = SmallUNet()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.0003)
    dataset = TensorDataset(*data['train'].tensors,prior)
    folder = Path(f'{seed}_{mode}')
    folder.mkdir(exist_ok=True)
    path = folder/'state.pt'
    first = 0
    if path.exists():
        state = torch.load(path,weights_only=True)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'])
        first = state['epoch']
    for epoch in range(first,20):
        clock=time.monotonic()
        model.train()
        for step,(image,_,label,limit) in enumerate(DataLoader(dataset,batch_size=2,shuffle=True)):
            if time.monotonic()>deadline:
                raise SystemExit('Time budget reached')
            valid = (label==1).flatten(1).any(1)
            if not valid.any():
                continue
            logits = model(image.float()/255)['out']
            weights = torch.stack([(label==1).sum(),(label==0).sum()]).clamp_min(1).float()
            loss = F.cross_entropy(logits,label.long(),weight=weights/weights.sum(),ignore_index=255)
            area = logits.softmax(1)[:,1].mean((1,2))
            loss += 8*(area[valid]-limit[valid]).relu().mean()
            assert torch.isfinite(loss)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if epoch==0 and step in [10,50]:
                print(seed,mode,step+1,'batches',round(time.monotonic()-clock,2),'seconds',flush=True)
        torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),rng=torch.get_rng_state(),epoch=epoch+1),folder/'next.pt')
        (folder/'next.pt').replace(path)
        print(seed,mode,epoch+1,'/20',round(time.monotonic()-clock,2),'seconds',flush=True)
    return {split:evaluate(model,data[split]) for split in ['val','test']}


data = prepare()
limits = area_prior(data['train'])
report = Path('summary.json')
results = json.loads(report.read_text()) if report.exists() else {}
for seed in (42,43,44):
    for mode,thresholds in [('fixed',torch.full_like(limits,.03)),('adaptive',limits)]:
        key=f'{seed}_{mode}'
        if key not in results:
            results[key]=train(seed,mode,thresholds,data)
            save(report,results)
            print(key,results[key],flush=True)
print('Complete',flush=True)
