"""Validation-selected confidence policies for paired greenhouse checkpoints."""
from pathlib import Path
import argparse
import itertools
import json
import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from evaluate import mask_iou, matches

GRID = (0.15, 0.25, 0.35, 0.45, 0.55, 0.65)
CUTOFF = 92  # 25th percentile of scaled ground-truth areas in the training split


def read_masks(path, height, width):
    masks = []
    for line in path.read_text().splitlines():
        coords = np.array(line.split()[1:], dtype=float).reshape(-1, 2)
        poly = np.clip(np.rint(coords * [width, height]), 0, [width-1, height-1])
        binary = np.zeros((height, width), np.uint8)
        cv2.fillPoly(binary, [poly.astype(np.int32)], 1)
        masks.append(binary.astype(bool))
    return masks


def collect(net, folder, split):
    observations = []
    for path in sorted((folder/'images'/split).glob('*.jpg')):
        result = net.predict(path, imgsz=640, device='cpu', conf=min(GRID),
                             iou=.7, max_det=500, retina_masks=True, verbose=False)[0]
        h, w = result.orig_shape
        scale = (640 / max(h, w))**2
        truth = read_masks(folder/'labels'/split/(path.stem+'.txt'), h, w)
        predictions = [] if result.masks is None else result.masks.data.numpy() > .5
        scores = result.boxes.conf.numpy()
        small_truth = np.array([m.sum()*scale <= CUTOFF for m in truth], dtype=bool)
        small_pred = np.array([m.sum()*scale <= CUTOFF for m in predictions], dtype=bool)
        observations.append((mask_iou(truth, predictions), scores, small_truth, small_pred))
    assert len(observations) == {'val':126, 'test':149}[split]
    return observations


def score(observations, thresholds):
    hits = total = proposals = small_hits = small_total = 0
    for overlaps, conf, small_truth, small_pred in observations:
        keep = conf >= np.where(small_pred, *thresholds)
        pairs = matches(overlaps[:, keep], .5)
        total += len(small_truth)
        proposals += int(keep.sum())
        hits += len(pairs)
        small_total += int(small_truth.sum())
        small_hits += sum(int(small_truth[i]) for i, _, _ in pairs)
    return dict(thresholds=thresholds, tp=hits, fp=proposals-hits, fn=total-hits,
                small_hits=small_hits, small_gt=small_total,
                precision=hits/max(1, proposals), recall=hits/total,
                small_recall=small_hits/small_total, f1=2*hits/(total+proposals))


def evaluate(folder, name):
    checkpoint = folder/'runs'/name/'weights/last.pt'
    net = YOLO(checkpoint)
    val = collect(net, folder, 'val')
    fixed = score(val, (.25, .25))
    policies = [score(val, t) for t in itertools.product(GRID, repeat=2)]
    eligible = [s for s in policies if s['small_hits'] >= fixed['small_hits']]
    def rank(s):
        return s['f1'], s['precision'], -abs(s['thresholds'][0]-s['thresholds'][1])
    global_best = max((s for s in eligible if len(set(s['thresholds'])) == 1), key=rank)
    selected = dict(fixed=fixed, global_best=global_best, size_aware=max(eligible, key=rank))
    test = collect(net, folder, 'test')
    output = {k:score(test, v['thresholds']) for k,v in selected.items()}
    assert output['fixed']['small_gt'] == 914
    result = dict(validation=selected, test=output, validation_grid=policies)
    dest = folder/(name+'_policy.json')
    dest.with_suffix('.tmp').write_text(json.dumps(result, indent=2))
    dest.with_suffix('.tmp').replace(dest)
    print(folder.name, name, output, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('model', choices=['baseline','p2'])
    args = parser.parse_args()
    torch.set_num_threads(2)
    evaluate(args.folder, args.model)
