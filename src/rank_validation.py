"""Validation-only foreground retrieval diagnostics at fixed area budgets."""
from pathlib import Path
import json
import numpy as np
import torch
import train_chain_low_memory as pipeline

torch.set_num_threads(4)
base=Path('low_memory_01/runs')
def load(path):
    model=pipeline.model()
    model.load_state_dict(torch.load(path,map_location=pipeline.DEVICE,weights_only=True))
    return model.eval()

@torch.inference_mode()
def evaluate(path, data, fruit):
    net=load(path)
    budgets=[1,3,5,10]
    hits=np.zeros(len(budgets))
    total=area=pixels=frames=0
    for index,(img,_,mask) in enumerate(data):
        truth=mask.numpy().ravel()==1
        if not truth.any():
            continue
        frames+=1
        values=net(pipeline.inputs(img[None],fruit))['out'].softmax(1)[0,1].cpu().numpy().ravel()
        assert np.isfinite(values).all()
        shuffled=np.random.default_rng(42+index).permutation(values.size)
        ranked=shuffled[np.argsort(-values[shuffled],kind='stable')]
        total+=truth.sum()
        area+=(values>.5).sum()
        pixels+=values.size
        for j,budget in enumerate(budgets):
            hits[j]+=truth[ranked[:round(values.size*budget/100)]].sum()
    return dict(frames=frames,positive_pixels=int(total),predicted_area=float(area/pixels),
                annotated_recall_at_percent=dict(zip(budgets,hits/total)))

if __name__=='__main__':
    data=pipeline.prepare()['val']
    fruit=load(base/'fruit/best.pt')
    results={}
    for root in [base,Path('followup_01/runs')]:
        for path in sorted(root.glob('*/best.pt')):
            name=path.parent.name
            if name in ('pilot','fruit'): continue
            results[name]=evaluate(path,data,fruit if 'guided' in name else None)
            print(name,results[name],flush=True)
    Path('rank_validation.json').write_text(json.dumps(results,indent=2))
