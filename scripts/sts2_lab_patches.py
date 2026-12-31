"""Controlled multi-resolution experiment on local image evidence and ranked action proposals."""
import json,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sts2_lab import setup,LAB,save,write,read,block,sha
from sts2_lab_temporal import inputs,load,DATA,K,matches
from sts2_lab_options import options,scores

def crop(item):
    path,coords=item
    with Image.open(DATA/path) as img:
        img=img.convert('RGB')
        w,h=img.size
        patches=[]
        for x,y,u,v in coords:
            # Retain the same field of view at two sampling resolutions.
            col,row=round(x*w),round(y*h)
            crop=img.crop((col-95,row-140,col+95,row+50))
            patches.append(np.array(crop.resize((48,48),Image.Resampling.BILINEAR)))
        return np.stack(patches)

def extract(name,ds):
    t=time.perf_counter()
    rows=read(name)
    xy=ds[3].cpu().numpy()
    result=torch.empty((len(rows),K,48,48,3),dtype=torch.uint8)
    with ThreadPoolExecutor(5) as pool:
        for i in range(0,len(rows),128):
            chunk=[(r['image'],xy[j]) for j,r in enumerate(rows[i:i+128],i)]
            result[i:i+len(chunk)].copy_(torch.from_numpy(np.stack(list(pool.map(crop,chunk)))))
            if i%1024==0:print(name,i,round(time.perf_counter()-t,1),flush=True)
    return result.permute(0,1,4,2,3)

class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch=nn.Sequential(block(3,12,2),block(12,24,2),block(24,32,2),block(32,32,2),
            nn.Flatten(),nn.Linear(288,64),nn.LayerNorm(64))
        self.context=nn.Sequential(nn.LayerNorm(160),nn.Linear(160,64))
        self.token=nn.Sequential(nn.LayerNorm(96),nn.Linear(96,32))
        self.out=nn.Sequential(nn.Linear(164,96),nn.SiLU(),nn.Dropout(.15),nn.Linear(96,1))
    def forward(self,patch,h,local,xy,low):
        a=patch.flatten(0,1).float()/127.5-1
        if low:
            a=F.interpolate(F.interpolate(a,size=(24,24),mode='area'),size=(48,48),mode='bilinear',align_corners=False)
        embedding=self.patch(a).view(len(h),K,64)
        z=torch.cat([embedding,self.context(h)[:,None].expand(-1,K,-1),self.token(local),xy*3],-1)
        return self.out(z).squeeze(-1)

def train(tr,va,x,v,target,low):
    torch.manual_seed(712)
    m=Head().cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.02)
    t=time.perf_counter()
    h,_,local,xy,_,prior,y,*_=tr
    hv,_,lv,xv,_,pv,yv,*_=va
    truth=matches(xv,yv)
    best=-1e9
    history=[]
    name='coarse' if low else 'fine'
    for epoch in range(1,11):
        m.train()
        if epoch==7:opt.param_groups[0]['lr']=.00025
        for idx in torch.randperm(len(h)).split(96):
            j=idx.cuda()
            logit=m(x[idx].cuda(),h[j],local[j],xy[j],low)
            loss=F.cross_entropy(logit,target[j])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        with torch.no_grad():
            m.eval()
            dev=torch.cat([m(v[idx].cuda(),hv[idx],lv[idx],xv[idx],low) for idx in torch.arange(len(hv)).split(96)])
            for alpha in [.05,.15,.3,.6,1.]:
                ix=(pv+alpha*dev).argmax(1)
                hit=int(truth[torch.arange(len(hv)),ix].sum())
                changes=int((ix!=pv.argmax(1)).sum())
                item=dict(epoch=epoch,alpha=alpha,hit=hit,changes=changes)
                history.append(item)
                score=hit-.02*changes
                if score>best:
                    best=score
                    selected=item
                    save(LAB/(name+'-patch.pt'),m)
        print(name,epoch,selected,flush=True)
    return dict(selected=selected,history=history,seconds=round(time.perf_counter()-t,2))

def run():
    setup()
    p=load(LAB/'temporal.student.pt')
    tr,va=[inputs(p.base,p.risk,n) for n in ('train','val')]
    start=time.perf_counter()
    v=extract('val',va)
    x=extract('train',tr)
    t=time.perf_counter()-start
    valid,_,pref=scores(tr[3],options('train'))
    truth=matches(tr[3],tr[6]).float()
    truth=truth/truth.sum(-1,keepdim=True).clamp_min(1)
    soft=pref/pref.sum(1,keepdim=True).clamp_min(1e-6)
    target=torch.where(valid[:,None],.55*truth+.45*soft,truth)
    report=dict(seconds_to_extract=round(t,2),baseline=int(matches(va[3],va[6])[torch.arange(len(v)),va[5].argmax(1)].sum()))
    for low in (True,False):
        report['coarse' if low else 'fine']=train(tr,va,x,v,target,low)
        write(LAB/'patches.json',report)
if __name__=='__main__':run()
