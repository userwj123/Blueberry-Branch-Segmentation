"""Paired late fusion of greenhouse fruit masks. All cutoffs chosen on validation."""
import json
import os
import time
from pathlib import Path
from statistics import mean
import numpy as np
import torch
from ultralytics import YOLO
from evaluate import matches, metrics
from mask_overlap import compact, overlap
from size_policy import read_masks

torch.set_num_threads(4)
root = Path.cwd()
original = Path(os.environ['GREENHOUSE_ROOT']) / 's42'
folders = [original] + [root/f'fold{i}' for i in range(1,5)]
grid = (.15, .20, .25, .30, .35, .40, .45, .50, .55)
methods = ('baseline','p2','equal','scale','scale_agreement')


def infer(net,path):
    pred = net.predict(path,device='cpu',imgsz=640,conf=.15,iou=.7,
                       max_det=500,retina_masks=True,verbose=False)[0]
    masks = [] if pred.masks is None else [compact(m.numpy().astype(bool)) for m in pred.masks.data]
    return masks,pred.boxes.conf.numpy(),pred.orig_shape


def matrix(left,right):
    return np.array([[overlap(a,b) for b in right] for a in left]).reshape(len(left),len(right))


def collect(folder,split,nets,cut):
    start = time.monotonic()
    data = []
    times = []
    frames = sorted((folder/'images'/split).glob('*.jpg'))
    for i,path in enumerate(frames):
        t = time.monotonic()
        a,sa,shape = infer(nets[0],path)
        t1 = time.monotonic()
        b,sb,_ = infer(nets[1],path)
        t2 = time.monotonic()
        h,w = shape
        scale = (640/max(h,w))**2
        masks = a+b
        scores = np.concatenate((sa,sb))
        n = len(a)
        cross = matrix(a,b)
        shared = matches(cross,.5)
        paired = {i for i,_,_ in shared} | {n+j for _,j,_ in shared}
        singles = set(range(len(masks))) - paired
        size = np.array([m[4]*scale for m in masks])
        weight = size/(size+cut)
        weight[n:] = 1-weight[n:]
        groups = {'baseline':[(i,float(sa[i])) for i in range(n)],
                  'p2':[(n+j,float(sb[j])) for j in range(len(b))]}
        for method in methods[2:]:
            candidates = []
            for k in sorted(singles):
                factor = .5 if method=='equal' else weight[k]
                candidates.append((k,float(scores[k]*factor)))
            for u,v,iou in shared:
                v += n
                alpha = .5 if method=='equal' else (size[u]+size[v])/(size[u]+size[v]+2*cut)
                first,second = alpha*scores[u],(1-alpha)*scores[v]
                confidence = first+second
                if method=='scale_agreement':
                    confidence *= .5+.5*iou
                candidates.append((u if first>=second else v,float(confidence)))
            keep = []
            for k,score in sorted(candidates,key=lambda x:-x[1]):
                if all(overlap(masks[k],masks[j])<=.7 for j,_ in keep):
                    keep.append((k,score))
            groups[method]=keep[:500]
        if i: times.append([t1-t,t2-t1,time.monotonic()-t2])
        truth = [compact(m) for m in read_masks(folder/'labels'/split/(path.stem+'.txt'),h,w)]
        data.append((matrix(truth,masks),{k for k,m in enumerate(truth) if m[4]*scale<=cut},groups))
        if (i+1)%25==0:print(folder.name,split,i+1,len(frames),round(time.monotonic()-start,1),flush=True)
    return data,np.mean(times,axis=0).tolist()


def evaluate(data,method,threshold):
    tp=fp=fn=small=hits=0
    for iou,small_ids,groups in data:
        ids = [k for k,v in groups[method] if v>=threshold]
        paired = matches(iou[:,ids],.50)
        tp += len(paired)
        fp += len(ids)-len(paired)
        fn += len(iou)-len(paired)
        small += len(small_ids)
        hits += sum(u in small_ids for u,_,_ in paired)
    return dict(metrics(tp,fp,fn),small_gt=small,small_hits=hits,
                small_recall=hits/small if small else None,threshold=threshold)


def save(path,result):
    path.with_suffix('.tmp').write_text(json.dumps(result,indent=2,allow_nan=False))
    path.with_suffix('.tmp').replace(path)


folds = {}
for folder in folders:
    path = folder/'fusion_v1.json'
    if not path.exists():
        cut = json.loads((folder/'baseline_test.json').read_text())['small_area_cut']
        nets = [YOLO(folder/'runs'/name/'weights/last.pt') for name in ('baseline','p2')]
        val,_ = collect(folder,'val',nets,cut)
        best = {m:max((evaluate(val,m,t) for t in grid),key=lambda x:(x['f1'],x['precision'] or 0)) for m in methods}
        test,times = collect(folder,'test',nets,cut)
        scores = {m:evaluate(test,m,best[m]['threshold']) for m in methods}
        ref=json.loads((folder/'baseline_test.json').read_text())
        assert all(x['gt']==ref['tp']+ref['fn'] and x['small_gt']==ref['small_gt'] for x in scores.values())
        save(path,dict(validation=best,test=scores,cut=cut,frames=len(test),seconds_per_frame=times))
    folds[folder.name]=json.loads(path.read_text())
    macro={m:{key:mean(f['test'][m][key] for f in folds.values()) for key in ('precision','recall','small_recall','f1')} for m in methods}
    save(root/'fusion_summary.json',dict(folds=folds,macro=macro))
    print(folder.name,macro,flush=True)
print('All five fusion comparisons complete',flush=True)
