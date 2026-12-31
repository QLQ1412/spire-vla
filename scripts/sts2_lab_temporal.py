"""A recurrent score correction. The only memory is a detached 160-float image embedding."""
import time,json,torch,os,numpy as np
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sts2_lab import setup,split,LAB,write,save,sha,integrate,read,endpoints,stream
from sts2_lab_rank import propose,K,matches
from sts2_lab_runtime import load
from sts2_lab_affordance import Risk,DATA,small,VisualPolicy,stalls
from sts2_mouse_infer import decode,steady_click

class Change(nn.Module):
    def __init__(self,past=True):
        super().__init__()
        self.past=past
        self.observation=nn.Sequential(nn.LayerNorm(160),nn.Linear(160,40),nn.SiLU())
        self.local=nn.Sequential(nn.LayerNorm(96),nn.Linear(96,32),nn.SiLU())
        self.score=nn.Sequential(nn.Linear(116,64),nn.SiLU(),nn.Dropout(.1),nn.Linear(64,1))
    def forward(self,h,last,local,xy):
        before=last if self.past else h
        obs=torch.cat((self.observation(h),self.observation(before)),1)
        z=torch.cat((obs[:,None,:].expand(-1,K,-1),self.local(local),xy*3),-1)
        return self.score(z).squeeze(-1)

@torch.no_grad()
def features(base,risk,x):
    net=base.net
    fields=split(net,x,None)
    h,xy,score,local,pixels=propose(net,x,None,fields)
    r=risk.likelihood(x,fields[0])
    success=1-F.grid_sample(r.view(-1,1,54,96),xy[:,:,:2].unsqueeze(2)*2-1,align_corners=False)[:,0,:,0]
    prior=score+base.amount*base.judge(h,xy,score,local,pixels)
    return h,local,xy,prior,prior+success.clamp_min(1e-6).log()

class StreamPolicy(nn.Module):
    def __init__(self,base,risk,change):
        super().__init__()
        self.base=base
        self.risk=risk
        self.change=change
        self.prev=None
    def reset(self):self.prev=None
    @torch.inference_mode()
    def sample(self,x,q=None):
        assert len(x)==1
        h,local,xy,_,prior=features(self.base,self.risk,x)
        last=self.prev if self.prev is not None else torch.zeros_like(h)
        scores=prior+F.softplus(self.change(h,last,local,xy))
        if hasattr(self,'adapter'):scores=scores+self.adapter(h,local,xy)
        self.prev=h.detach()
        return integrate(self.base.net,h,xy[torch.arange(1,device=x.device),scores.argmax(1)],16)

def predecessor(rows):
    # Join on exact preceding requests in the same original run, within this split only.
    bypath={(DATA/r['image']).with_suffix('.cmd'):i for i,r in enumerate(rows)}
    idx=[-1]*len(rows)
    for d in {p.parent for p in bypath}:
        files=sorted(d.glob('*.cmd'))
        for a,b in zip(files,files[1:]):
            if a in bypath and b in bypath:idx[bypath[b]]=bypath[a]
    return torch.tensor(idx,device='cuda')

@torch.no_grad()
def inputs(base,risk,name):
    dest=LAB/(name+'-temporal.pt')
    signature=[sha(LAB/'rank.student.pt'),sha(LAB/'risk.pt'),sha(LAB.parent/('act1-'+name+'.jsonl'))]
    if dest.exists():
        c=torch.load(dest,weights_only=True,map_location='cpu')
        if signature==c['sig']:return [a.cuda() for a in c['data']]
    rows=read(name)
    idx=predecessor(rows)
    feats=[]
    for x,_,y in stream(name):
        for a,b in zip(x.split(24),y.split(24)):
            h,local,xy,raw,prior=features(base,risk,a.cuda())
            feats.append(tuple(v.cpu() for v in (h,local,xy,raw,prior,b)))
    h,local,xy,raw,prior,y=[torch.cat(g).cuda() for g in zip(*feats)]
    previous=h[idx].clone()
    previous[idx<0]=0
    # Only training uses the demonstration's next-click type as a supervised target.
    commands=[(DATA/r['image']).with_suffix('.cmd').read_text().split()[1] for r in rows]
    event=torch.tensor([k.startswith('NProceedButton:') for k in commands],device='cuda')
    skip=torch.tensor([k.startswith('NCardRewardAlternativeButton:') for k in commands],device='cuda')
    revisited=skip[idx]&(idx>=0)
    out=[h,previous,local,xy,raw,prior,y,event,revisited]
    torch.save(dict(sig=signature,data=[a.cpu() for a in out]),dest.with_suffix('.tmp'))
    os.replace(dest.with_suffix('.tmp'),dest)
    print(name,'valid pairs',int((idx>=0).sum()),'after skip',int(revisited.sum()),flush=True)
    return out

def train(tr,past):
    torch.manual_seed(513)
    model=Change(past).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    h,last,local,xy,_,prior,y,event,revisited=tr
    target=matches(xy,y)&event[:,None]
    for ep in range(12):
        for i in torch.randperm(len(h),device='cuda').split(192):
            logits=model(h[i],last[i],local[i],xy[i])
            loss=F.binary_cross_entropy_with_logits(logits,target[i].float(),pos_weight=logits.new_tensor(3.))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return model.eval()

@torch.no_grad()
def score(base,inputs,models):
    h,last,local,xy,raw,prior,y,event,revisited=inputs
    out={}
    for name,model in [('rank',None),('risk',None),*models.items()]:
        logits=raw if name=='rank' else prior
        if model is not None:logits=logits+F.softplus(model(h,last,local,xy))
        top=logits.argmax(1)
        pred=torch.cat([integrate(base.net,h[ix],xy[ix,top[ix]],16) for ix in torch.arange(len(h)).split(256)])
        p=np.stack([steady_click(a) for a in pred.cpu().numpy()])
        down=(p[:,:,2]>=.5).argmax(1)
        actual=np.stack([p[np.arange(len(p)),down,:2],p[:,-1,:2]],1)
        delta=np.linalg.norm((actual-endpoints(y).cpu().numpy().reshape(-1,2,2))*[1920,1080],axis=-1)
        ok=np.array(['rejected' not in decode(a,[0,0,1920,1080]) for a in p])
        hit=(delta.max(1)<=64)&ok
        out[name]=dict(hit=int(hit.sum()),invalid=int((~ok).sum()),after_skip_n=int(revisited.sum()),
                       after_skip_hit=int(hit[revisited.cpu().numpy()].sum()),proceed=int(hit[event.cpu().numpy()].sum()),
                       changed=int((top!=prior.argmax(1)).sum()))
    return out

@torch.no_grad()
def replay(base,risk,models):
    history=[]
    for p in sorted((DATA/'flow-pilot').glob('batch-*/*/ended')):
        if p.read_text().strip()!='unchanged':continue
        files=sorted(p.parent.glob('*.ack'))[-6:]
        for a,b in zip(files,files[1:]):
            if 'NCardRewardAlternativeButton:' not in a.with_suffix('.state').read_text():continue
            lines=b.with_suffix('.state').read_text().splitlines()
            if any(x.startswith('NCardRewardAlternativeButton:') for x in lines):continue
            pts={s[0]:tuple(map(int,s[1:])) for l in lines if len(s:=l.split())==3}
            if not ('NProceedButton:ProceedButton' in pts and 'reward:CardReward' in pts):continue
            imgs=[]
            for f in (a,b):
                with Image.open(f.with_suffix('.png')) as im:imgs.append(small(im))
            x=torch.tensor(np.stack(imgs),device='cuda')
            h,local,xy,raw,prior=features(base,risk,x)
            row=dict(batch=p.parent.parent.name,seed=p.parent.name,frame=b.stem)
            for name,model in [('rank',None),('risk',None),*models.items()]:
                logits=raw[1:] if name=='rank' else prior[1:]
                if model is not None:logits=logits+F.softplus(model(h[1:],h[:1],local[1:],xy[1:]))
                path=integrate(base.net,h[1:],xy[1,logits.argmax(1)],16)[0].cpu().numpy()
                action=decode(steady_click(path),(0,0,1920,1080))
                down=next((e for e in action['events'] if e['kind']=='down'),None)
                if not down:row[name]='invalid';continue
                row[name]=next((k.split(':')[0] for k,v in pts.items() if k.startswith(('reward:','NProceedButton:')) and
                                np.linalg.norm(np.array([down['x'],down['y']])-v)<=48),'other')
            history.append(row)
    return history

def run():
    setup()
    base=load(LAB/'rank.student.pt')
    risk=Risk().cuda().eval()
    risk.load_state_dict(torch.load(LAB/'risk.pt',map_location='cpu',weights_only=True))
    tr=inputs(base,risk,'train')
    models={key:train(tr,key=='temporal') for key in ['static','temporal']}
    for k,m in models.items():save(LAB/(k+'.pt'),m)
    report={}
    for name in ['val','test']:
        report[name]=score(base,inputs(base,risk,name),models)
        print(name,report[name],flush=True)
        write(LAB/'temporal.json',report)
    report['cycles']=replay(base,risk,models)
    report['stalls']=stalls(VisualPolicy(base,risk))
    write(LAB/'temporal.json',report)

if __name__=='__main__':run()
