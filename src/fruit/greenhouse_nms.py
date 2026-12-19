"""Compare box and mask suppression on the same greenhouse candidates."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import nms
from ultralytics import YOLO
from mask_overlap import compact, overlap
from size_policy import read_masks, score

torch.set_num_threads(2)
folder = Path(sys.argv[1])
model = sys.argv[2] if len(sys.argv) > 2 else 'p2'
reference = json.loads((folder / f'{model}_test.json').read_text())
cutoff = reference['small_area_cut']
net = YOLO(folder / 'runs' / model / 'weights/last.pt')
groups = {'box':[], 'mask':[]}
for path in sorted((folder/'images/test').glob('*.jpg')):
    pred = net.predict(path, device='cpu', imgsz=640, conf=.25, iou=1.,
                       max_det=30000, retina_masks=True, verbose=False)[0]
    h, w = pred.orig_shape
    masks = [] if pred.masks is None else [compact(m.numpy().astype(bool)) for m in pred.masks.data]
    conf = pred.boxes.conf
    box_keep = nms(pred.boxes.xyxy, conf, .7)[:500].tolist()
    mask_keep = []
    for j in conf.argsort(descending=True, stable=True).tolist():
        if all(overlap(masks[j], masks[k]) <= .7 for k in mask_keep):
            mask_keep.append(j)
        if len(mask_keep) == 500:
            break
    truth = [compact(m) for m in read_masks(folder/'labels/test'/(path.stem+'.txt'), h, w)]
    small = np.array([m[4]*(640/max(h,w))**2 <= cutoff for m in truth], dtype=bool)
    for name, keep in [('box',box_keep),('mask',mask_keep)]:
        ious = np.array([[overlap(g,masks[i]) for i in keep] for g in truth]).reshape(len(truth),len(keep))
        groups[name].append((ious,conf.numpy()[keep],small,np.zeros(len(keep),dtype=bool)))
assert len(groups['box']) == len(list((folder/'labels/test').glob('*.txt'))) > 0
out = {name:score(rows,(.25,.25)) for name,rows in groups.items()}
assert out['box']['small_gt'] == out['mask']['small_gt'] == reference['small_gt']
for row in out.values():
    assert row['tp'] + row['fn'] == reference['tp'] + reference['fn']
dest = folder / ('paired_nms.json' if model == 'p2' else 'baseline_nms.json')
dest.with_suffix('.tmp').write_text(json.dumps(out,indent=2))
dest.with_suffix('.tmp').replace(dest)
print(folder.name, out, flush=True)
