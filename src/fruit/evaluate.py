"""Fixed-threshold, one-to-one instance mask evaluation on the manual test split."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path.cwd()
def write_json(p,v): p.write_text(json.dumps(v,indent=2))


def matches(iou, threshold):
    """Maximize valid pair count first, then total IoU; never reuse an instance."""
    if not iou.size:
        return []
    valid = iou >= threshold
    reward = valid * (min(iou.shape) + 1 + iou)
    rows, cols = linear_sum_assignment(reward, maximize=True)
    return [(int(r), int(c), float(iou[r, c])) for r, c in zip(rows, cols) if valid[r, c]]


def metrics(tp, fp, fn):
    def divide(a, b):
        return a / b if b else None
    return dict(tp=tp, fp=fp, fn=fn, gt=tp+fn, predictions=tp+fp,
                acc_user=divide(tp, tp+fn), precision=divide(tp, tp+fp),
                recall=divide(tp, tp+fn), f1=divide(2*tp, 2*tp+fp+fn),
                instance_jaccard=divide(tp, tp+fp+fn))


def mask_iou(gt, pred):
    result = np.zeros((len(gt), len(pred)), dtype=np.float64)
    def info(mask):
        ys, xs = np.nonzero(mask)
        return (int(xs.min()), int(ys.min()), int(xs.max())+1, int(ys.max())+1, len(xs)) if len(xs) else (0,0,0,0,0)
    ginfo, pinfo = [info(m) for m in gt], [info(m) for m in pred]
    for i, g in enumerate(ginfo):
        for j, p in enumerate(pinfo):
            x0, y0, x1, y1 = max(g[0],p[0]), max(g[1],p[1]), min(g[2],p[2]), min(g[3],p[3])
            if x1 <= x0 or y1 <= y0:
                continue
            intersection = np.count_nonzero(gt[i][y0:y1,x0:x1] & pred[j][y0:y1,x0:x1])
            result[i,j] = intersection / (g[4]+p[4]-intersection)
    return result


def self_check():
    # A duplicate may match a fruit only once; maximize cardinality before IoU.
    assert len(matches(np.array([[.9,.8]]), .5)) == 1
    assert len(matches(np.array([[.9,.6],[.6,.4]]), .5)) == 2
    assert matches(np.zeros((0,3)), .5) == []
    a = np.zeros((5,5),bool); a[1:3,1:3] = True
    assert mask_iou([a],[a])[0,0] == 1
    assert metrics(9,0,1)['acc_user'] == .9
    assert metrics(9,2,1)['precision'] == 9/11


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    self_check()
    import torch
    torch.set_num_threads(4)
    size = int(sys.argv[1])
    from ultralytics import YOLO
    records = json.loads(Path('records.json').read_text()); audit=dict(instances=4604,images=len(records))
    base = ROOT
    output = ROOT / f'result{size}'
    output.mkdir(exist_ok=True, parents=True)
    checkpoint = ROOT / f'{size}.pt'
    model = YOLO(str(checkpoint), task='segment')
    settings = dict(imgsz=size, conf=.25, iou=.7, max_det=500, retina_masks=True,
                    device='cpu', half=False, augment=False, verbose=False)
    all_rows, detail = [], []
    for index, record in enumerate(sorted(records, key=lambda r:r['image'])):
        result = model.predict(str(base/record['image']), **settings)[0]
        h,w = result.orig_shape
        gt = []
        for line in (base/record['label']).read_text(encoding='utf-8').splitlines():
            coords = np.array(line.split()[1:],dtype=float).reshape(-1,2)
            points = np.rint(coords * [w,h]).astype(np.int32)
            points[:,0] = np.clip(points[:,0],0,w-1)
            points[:,1] = np.clip(points[:,1],0,h-1)
            mask = np.zeros((h,w),np.uint8)
            cv2.fillPoly(mask,[points],1)
            gt.append(mask.astype(bool))
        confidence = result.boxes.conf.cpu().numpy()
        pred = result.masks.data.cpu().numpy() > .5 if result.masks is not None else np.empty((0,h,w),bool)
        assert pred.shape == (len(confidence),h,w)
        ious = mask_iou(gt,pred)
        current = dict(image=record['image'],gt=len(gt),prediction_confidence=confidence.tolist(),settings=[])
        for conf in (.25,.5):
            keep = np.flatnonzero(confidence >= conf)
            for threshold in (.5,.75):
                pairs = matches(ious[:,keep],threshold)
                row = dict(image=record['image'],confidence_threshold=conf,mask_iou_threshold=threshold,
                           **metrics(len(pairs),len(keep)-len(pairs),len(gt)-len(pairs)))
                all_rows.append(row)
                current['settings'].append(dict(**row,matched_pairs=[dict(gt_index=g,pred_index=int(keep[p]),mask_iou=v) for g,p,v in pairs],
                    unmatched_gt=[g for g in range(len(gt)) if g not in {x[0] for x in pairs}],
                    unmatched_prediction=[int(p) for p in keep if p not in {int(keep[x[1]]) for x in pairs}]))
        detail.append(current)
        if (index+1)%10 == 0:
            print(f'Processed {index+1}/{len(records)} manual test images',flush=True)
    totals = []
    for conf in (.25,.5):
        for threshold in (.5,.75):
            rows = [r for r in all_rows if r['confidence_threshold']==conf and r['mask_iou_threshold']==threshold]
            total = metrics(*[sum(r[k] for r in rows) for k in ('tp','fp','fn')])
            total.update(confidence_threshold=conf,mask_iou_threshold=threshold,
                         macro_acc_user=float(np.mean([r['acc_user'] for r in rows if r['acc_user'] is not None])),
                         perfect_images=sum(r['fp']==0 and r['fn']==0 for r in rows))
            assert total['gt']==audit['instances']
            totals.append(total)
    summary = dict(dataset_audit=audit,checkpoint=str(checkpoint.relative_to(ROOT)),
                   checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                   prediction_settings=settings,matching='maximum-cardinality then maximum-total-mask-IoU one-to-one assignment',
                   gt_rasterization='original image grid, normalized coordinates times width/height, nearest integer, clipped, cv2.fillPoly',
                   acc_definition='User-defined fruit success rate TP/(TP+FN), identical to Recall; standard classification accuracy is undefined without instance TN.',
                   primary=dict(confidence_threshold=.25,mask_iou_threshold=.5),totals=totals,status='complete')
    write_json(output/'summary.json',summary)

if __name__=='__main__': main()
