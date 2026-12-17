"""Validation-only diagnostics. Unknown pixels never contribute binary errors."""
from pathlib import Path
import json, time, csv, traceback
import cv2
import numpy as np
import torch
import train_chain_low_memory as tr
from rank_validation import load

out=Path('area_check_01')
status=out/'status.txt'
models=['rgb_area','guided_area','rgb_area_structure','guided_area_structure']
def state(msg):
    status.write_text(msg+'\n')
    print(msg,flush=True)

def wait_for_training():
    summary=Path('area_01/validation.json')
    deadline=time.monotonic()+12*3600
    while time.monotonic()<deadline:
        if summary.exists():
            try:
                if set(models)<=json.loads(summary.read_text()).keys():
                    return
            except json.JSONDecodeError:
                pass
        if 'Traceback (most recent call last)' in Path('area_01/chain.log').read_text():
            raise RuntimeError('Area training stopped: inspect area_01/chain.log')
        time.sleep(30)
    raise TimeoutError('Training incomplete after 12 hours')

@torch.inference_mode()
def validate():
    torch.set_num_threads(4)
    data=tr.prepare()['val']
    rows=[r for r in json.loads(Path('manifest_portable.json').read_text()) if r['split']=='val']
    assert len(rows)==len(data)==126
    ids=[i for i,row in enumerate(rows) if row['branches']]
    assert len(ids)==95
    samples=set(np.array(ids)[np.linspace(0,len(ids)-1,8,dtype=int)])
    samples.update([i for i,row in enumerate(rows) if not row['branches']][:2])
    fruit=load(Path('low_memory_01/runs/fruit/best.pt'))
    summary={}
    for name in ['rgb','rgb_topology','fruit_guided','fruit_guided_topology']+models:
        state('evaluating '+name)
        folder=out/name
        folder.mkdir(exist_ok=True)
        root='area_01' if name in models else 'low_memory_01'
        net=load(Path(root)/'runs'/name/'best.pt')
        hint=fruit if 'guided' in name else None
        records=[]
        for i,(image,_,target) in enumerate(data):
            score=net(tr.inputs(image[None],hint))['out'].softmax(1)[0,1].numpy()
            assert np.isfinite(score).all()
            truth=target.numpy()==1
            pred=score>.5
            order=np.random.default_rng(42+i).permutation(score.size)
            order=order[np.argsort(-score.ravel()[order],kind='stable')]
            row=dict(image=rows[i]['image'],positive=int(truth.sum()),area=float(pred.mean()),hits=int((truth&pred).sum()))
            for k in (1,3,5,10):
                row['hits_top'+str(k)]=int(truth.ravel()[order[:round(score.size*k/100)]].sum())
            records.append(row)
            if i in samples:
                rgb=image.permute(1,2,0).numpy()
                def overlay(mask,color):
                    v=rgb.copy()
                    v[mask]=.4*v[mask]+.6*np.array(color)
                    return v
                top=np.zeros(score.size,bool)
                top[order[:round(score.size*.05)]]=True
                panel=np.hstack([rgb,overlay(truth,[0,240,220]),overlay(pred,[255,120,0]),overlay(top.reshape(score.shape),[255,120,0])])
                assert cv2.imwrite(str(folder/Path(row['image']).name),cv2.cvtColor(panel,cv2.COLOR_RGB2BGR))
        with (folder/'frames.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
        valid=[r for r in records if r['positive']]
        total=sum(r['positive'] for r in valid)
        assert total==81276
        summary[name]=dict(annotated_frames=len(valid),area=float(np.mean([r['area'] for r in valid])),
            blank_frames=sum(r['area']==0 for r in valid),near_full_frames=sum(r['area']>.9 for r in valid),
            unknown_frame_area=float(np.mean([r['area'] for r in records if not r['positive']])),
            **{key.replace('hits','recall'):sum(r[key] for r in valid)/total for key in valid[0] if key.startswith('hits')})
        (out/'summary.json').write_text(json.dumps(summary,indent=2))
    state('complete')

try:
    state('waiting for four completed area models')
    wait_for_training()
    validate()
except Exception as exc:
    state('failed '+repr(exc))
    raise
