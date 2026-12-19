import json,time
from pathlib import Path
import cv2,numpy as np,torch
from torchvision.ops import nms
from ultralytics import YOLO
from evaluate import matches,metrics

def compact(m):
    x,y,w,h=cv2.boundingRect(m.astype(np.uint8))
    crop=m[y:y+h,x:x+w].copy()
    return x,y,x+w,y+h,int(crop.sum()),crop

def overlap(a,b):
    x,y=max(a[0],b[0]),max(a[1],b[1])
    r,s=min(a[2],b[2]),min(a[3],b[3])
    if r<=x or s<=y:return 0.
    t=np.count_nonzero(a[5][y-a[1]:s-a[1],x-a[0]:r-a[0]] & b[5][y-b[1]:s-b[1],x-b[0]:r-b[0]])
    return t/max(1,a[4]+b[4]-t)

torch.set_num_threads(4)
model=YOLO('960.pt')
rows=[]
start=time.monotonic()
for rec in sorted(json.loads(Path('records.json').read_text()),key=lambda r:r['image']):
    res=model.predict(rec['image'],imgsz=960,conf=.25,iou=1.,max_det=30000,retina_masks=True,device='cpu',half=False,verbose=False)[0]
    boxes=res.boxes.xyxy.cpu()
    scores=res.boxes.conf.cpu()
    masks=[compact(m.cpu().numpy().astype(bool)) for m in res.masks.data] if res.masks is not None else []
    gt=[]
    h,w=res.orig_shape
    for line in Path(rec['label']).read_text().splitlines():
        pts=np.rint(np.array(line.split()[1:],float).reshape(-1,2)*[w,h]).astype('int32')
        mask=np.zeros((h,w),'uint8')
        cv2.fillPoly(mask,[np.clip(pts,[0,0],[w-1,h-1]).astype('int32')],1)
        gt.append(compact(mask))
    t=time.perf_counter()
    bk=nms(boxes,scores,.7)[:500].tolist()
    box_seconds=time.perf_counter()-t
    t=time.perf_counter()
    mk=[]
    for j in scores.argsort(descending=True,stable=True).tolist():
        if all(overlap(masks[j],masks[k])<=.7 for k in mk):mk.append(j)
        if len(mk)==500:break
    mask_seconds=time.perf_counter()-t
    row={'image':rec['image'],'candidates':len(masks),'gt':len(gt),'box_seconds':box_seconds,'mask_seconds':mask_seconds}
    for name,keep in [('box',bk),('mask',mk)]:
        mat=np.array([[overlap(g,masks[k]) for k in keep] for g in gt]).reshape(len(gt),len(keep))
        ids=[int(g) for g,k,v in matches(mat,.5)]
        row[name]=dict(tp=len(ids),fp=len(keep)-len(ids),fn=len(gt)-len(ids),ids=ids)
    rows.append(row)
    if len(rows)%5==0:print(len(rows),'frames;',round(time.monotonic()-start,1),'seconds',flush=True)
assert len(rows)==100 and sum(r['gt'] for r in rows)==4604
out={name:metrics(*[sum(r[name][k] for r in rows) for k in ['tp','fp','fn']]) for name in ['box','mask']}
out.update(gained=sum(len(set(r['mask']['ids'])-set(r['box']['ids'])) for r in rows),lost=sum(len(set(r['box']['ids'])-set(r['mask']['ids'])) for r in rows),elapsed=time.monotonic()-start)
Path('mask_nms_rows.json').write_text(json.dumps(rows))
Path('mask_nms_summary.json').write_text(json.dumps(out,indent=2))
print(out,flush=True)
