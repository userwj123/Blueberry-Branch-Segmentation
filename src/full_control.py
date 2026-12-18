"""Matched epoch-20 comparison against selectively traced branch polygons."""
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from skimage.morphology import skeletonize
import matched_training as base

def scores(net, hint, dataset, folder):
    folder.mkdir()
    counts=np.zeros(9,dtype=np.float64)
    examples=set(np.linspace(0,94,8,dtype=int))
    n=0
    net.eval()
    with torch.inference_mode():
        for i,(image,_,mask) in enumerate(dataset):
            truth=mask.numpy()==1
            if not truth.any():
                continue
            prob=net(base.inputs(image[None],hint))['out'].softmax(1)[0,1].cpu().numpy()
            assert np.isfinite(prob).all()
            pred=prob>.5
            a,b=skeletonize(pred),skeletonize(truth)
            def near(x):
                return cv2.dilate(x.astype('uint8'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))>0
            idx=np.random.default_rng(42+i).permutation(prob.size)
            order=idx[np.argsort(-prob.ravel()[idx],kind='stable')]
            hits=[truth.ravel()[order[:round(prob.size*q)]].sum() for q in (.05,.10)]
            counts += [(truth&pred).sum(),truth.sum(),pred.sum(),a.sum(),b.sum(),
                       (a&near(b)).sum(),(b&near(a)).sum(),*hits]
            if n in examples:
                rgb=image.permute(1,2,0).numpy()
                def paint(m,color):
                    x=rgb.copy()
                    x[m]=.4*x[m]+.6*np.array(color)
                    return x
                panel=np.hstack([rgb,paint(truth,[0,240,220]),paint(pred,[255,130,0])])
                assert cv2.imwrite(str(folder/f'{i:03}.jpg'),cv2.cvtColor(panel,cv2.COLOR_RGB2BGR))
            n+=1
    tp,g,p,na,nb,pa,rb,h5,h10=counts
    assert n==95 and g==81276
    precision=pa/max(na,1)
    recall=rb/max(nb,1)
    return dict(frames=n,polygon_iou=tp/(g+p-tp),polygon_dice=2*tp/(g+p),
                skeleton_f1_2px_ellipse=2*precision*recall/max(precision+recall,1e-12),
                recall_top5=h5/g,recall_top10=h10/g,area=p/(n*prob.size))

torch.set_num_threads(3)
data=base.prepare()
train_mask=data['train'].tensors[2]
original=train_mask.clone()
active=(original==1).flatten(1).any(1)
assert active.sum()==213
train_mask[active]=(original[active]==1).byte()
assert (train_mask[~active]==255).all()
print('Full background proxy: 213 annotated frames, 62 unknown ignored',flush=True)
report={}
def record(name,net,hint=None):
    report[name]=scores(net,hint,data['val'],Path(name))
    Path('comparison.tmp').write_text(json.dumps(report,indent=2))
    Path('comparison.tmp').replace('comparison.json')
    print(name,report[name],flush=True)

def load(path):
    net=base.model()
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return net.eval()

def fit(name):
    base.train(name,data,20)
    record(name,load(Path('runs')/name/'last.pt'))

fit('full')
train_mask.copy_(original)
fruit=load('../low_memory_01/runs/fruit/best.pt')
record('rgb_area',load('../area_01/runs/rgb_area/best.pt'))
record('guided_area',load('../area_01/runs/guided_area/best.pt'),fruit)
fit('partial')
print('complete')
