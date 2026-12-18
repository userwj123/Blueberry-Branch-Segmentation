"""Small U-Net comparison with the same 384 x 288 training and evaluation protocol."""
from pathlib import Path
import json
import torch
from torch import nn
from torch.nn import functional as F
import area_trial as train
from rank_validation import load, evaluate

def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.GroupNorm(4,b),nn.ReLU(),
                         nn.Conv2d(b,b,3,padding=1),nn.GroupNorm(4,b),nn.ReLU())

class SmallUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.ModuleList([block(3,12),block(12,24),block(24,48)])
        self.mid=block(48,96)
        self.dec=nn.ModuleList([block(144,48),block(72,24),block(36,12)])
        self.head=nn.Conv2d(12,2,1)

    def forward(self,x):
        skips=[]
        for conv in self.enc:
            x=conv(x)
            skips.append(x)
            x=F.max_pool2d(x,2)
        x=self.mid(x)
        for conv,skip in zip(self.dec,reversed(skips)):
            x=F.interpolate(x,size=skip.shape[-2:],mode='bilinear',align_corners=False)
            x=conv(torch.cat([x,skip],1))
        return {'out':self.head(x)}

if __name__=='__main__':
    torch.set_num_threads(4)
    data=train.prepare()
    fruit=load('../low_memory_01/runs/fruit/best.pt')
    train.model=SmallUNet
    results={}
    for name,hint in [('rgb_unet',None),('guided_unet',fruit)]:
        print('Training',name,flush=True)
        net=train.train(name,data,20,fruit_model=hint)
        import rank_validation
        rank_validation.load=lambda path:net.eval()
        results[name]=rank_validation.evaluate(Path('runs')/name/'best.pt',data['val'],hint)
        Path('validation.json').write_text(json.dumps(results,indent=2))
    print('complete')
