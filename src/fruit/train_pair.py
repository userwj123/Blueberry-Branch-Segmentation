import os
os.environ['OMP_NUM_THREADS']='4'
from pathlib import Path
import copy,json,time,sys,yaml,cv2,numpy as np,torch
from ultralytics import YOLO
from ultralytics.utils.torch_utils import init_seeds
root=Path.cwd()
source = Path(os.environ['GREENHOUSE_ROOT']).resolve()
previous = Path(os.environ['FRUIT_CHECKPOINT_DIR']).resolve()
from evaluate import matches,mask_iou
torch.set_num_threads(4)
records=json.loads((source/'manifest_portable.json').read_text())
areas=[]
def masks_for(label,h,w):
    masks=[]
    for line in label.read_text().splitlines():
        pts=np.rint(np.array(line.split()[1:],float).reshape(-1,2)*[w,h]).astype('int32')
        mask=np.zeros((h,w),'uint8')
        cv2.fillPoly(mask,[np.clip(pts,[0,0],[w-1,h-1]).astype('int32')],1)
        masks.append(mask.astype(bool))
    return masks
for r in records:
    split=r['split']
    src=source/'data'/r['image']
    img=root/'images'/split/src.name
    lab=root/'labels'/split/(src.stem+'.txt')
    img.parent.mkdir(parents=True,exist_ok=True);lab.parent.mkdir(parents=True,exist_ok=True)
    if img.exists():
        if not img.samefile(src):
            raise FileExistsError(img)
    else:
        os.link(src,img)
    lines=[line.split() for line in (source/'data'/r['label']).read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    fruit=[' '.join(['0']+line[1:]) for line in lines if line[0]=='1']
    assert len(fruit)==r['fruits']
    lab.write_text('\n'.join(fruit))
    if split=='train':
        w,h=r['size'];areas.extend(m.sum()*(640/max(w,h))**2 for m in masks_for(lab,h,w))
cut=float(np.percentile(areas,25))
data=root/'fruit.yaml'
data.write_text(yaml.safe_dump(dict(path=str(root),train='images/train',val='images/val',test='images/test',names={0:'blueberry'})))
base=YOLO(previous/'640.pt')
seed = int(os.environ.get("TRIAL_SEED", "42"))
epochs = int(os.environ.get("TRIAL_EPOCHS", "5"))
for name in ('baseline','p2'):
    if name == 'p2':
        import p2_validation
    init_seeds(seed)
    cfg=copy.deepcopy(base.model.yaml)
    if name=='p2':
        cfg['head'][-1:]=[[16,1,'nn.Upsample',[None,2,'nearest']], [[-1,2],1,'Concat',[1]],[-1,2,'C3k2',[256,False]],[[25,16,19,22],1,'Segment',['nc',32,256]]]
    path=root/('yolo11n-'+name+'-seg.yaml');path.write_text(yaml.safe_dump(cfg))
    model=YOLO(path,task='segment')
    state={k:v for k,v in base.model.state_dict().items() if int(k.split('.')[1])<23}
    model.model.load_state_dict(state,strict=False)
    assert model.model.stride.tolist()==([8,16,32] if name=='baseline' else [4,8,16,32])
    print('START',name,'strides',model.model.stride.tolist(),'small area',cut,flush=True)
    # Pass initialized weights through the trainer's reconstruction step.
    model.save(root/(name+'_init.pt'))
    model=YOLO(root/(name+'_init.pt'))
    model.train(data=str(data),epochs=epochs,imgsz=640,batch=2,device=os.environ.get('TRIAL_DEVICE','cpu'),workers=0,seed=seed,optimizer='AdamW',lr0=.001,amp=False,mosaic=0,mixup=0,copy_paste=0,mask_ratio=2,overlap_mask=False,plots=False,project=str(root/'runs'),name=name,max_det=500)
    model=YOLO(Path(model.trainer.save_dir)/'weights/last.pt')
    tp=fp=fn=small=hit=0
    for img in sorted((root/'images/test').glob('*')):
        res=model.predict(img,device='cpu',imgsz=640,conf=.25,iou=.7,max_det=500,retina_masks=True,verbose=False)[0]
        h,w=res.orig_shape
        gt=masks_for(root/'labels/test'/(img.stem+'.txt'),h,w)
        pred=[] if res.masks is None else res.masks.data.numpy()>.5
        pairs=matches(mask_iou(gt,pred),.5)
        ids={g for g,_,_ in pairs}
        sizes=[i for i,m in enumerate(gt) if m.sum()*(640/max(h,w))**2<=cut]
        small+=len(sizes);hit+=len(set(sizes)&ids)
        tp+=len(ids);fp+=len(pred)-len(ids);fn+=len(gt)-len(ids)
    (root/(name+'_test.json')).write_text(json.dumps(dict(tp=tp,fp=fp,fn=fn,small_gt=small,small_hits=hit,small_area_cut=cut),indent=2))
