"""Learn a visual failed-click likelihood. No control IDs or game state in forward()."""
import torch,math,json,time
from torch import nn
from torch.nn import functional as F
from sts2_lab import (LAB,setup,teacher,load_tiny,split,fuse,release,integrate,read,stream,
                      data,write,save,block,sha,ROOT,measure)
from sts2_unified_cache import DATA,small
from sts2_lab_runtime import load
from sts2_lab_rank import propose
from PIL import Image
import numpy as np

def labels(name):
    rows=read(name)
    d=LAB/(name+'-occupancy.pt')
    version=sha(ROOT/('act1-'+name+'.jsonl'))
    if d.exists():
        obj=torch.load(d,map_location='cpu',weights_only=True)
        if obj['version']==version:return obj
    status=[]
    for r in rows:
        p=DATA/r['image']
        cmd=p.with_suffix('.cmd').read_text().split()[1]
        lines=p.with_suffix('.state').read_text().splitlines()
        loc={w[0]:tuple(map(int,w[1:])) for s in lines[1:] if len(w:=s.split())==3}
        slots=[xy for k,xy in loc.items() if k.startswith('NPotionHolder:') and xy[1]<80]
        filled=[xy for k,xy in loc.items() if k.startswith('NPotion:') and xy[1]<80]
        full=int(set(slots)==set(filled)) if len(slots) in (3,5) else -1
        offered=cmd.startswith(('reward:','NProceedButton:')) and 'reward:PotionReward' in loc
        xy=loc['reward:PotionReward'] if offered else (-999,-999)
        status.append([full,*xy,int(cmd=='reward:PotionReward'),len(slots)])
    obj=dict(version=version,labels=torch.tensor(status))
    torch.save(obj,d.with_suffix('.tmp'))
    d.with_suffix('.tmp').replace(d)
    return obj

class Risk(nn.Module):
    def __init__(self):
        super().__init__()
        self.context=nn.Sequential(block(3,16),block(16,24,2),block(24,24,2),
            nn.AdaptiveAvgPool2d((2,12)),nn.Flatten(),nn.Linear(576,64),nn.SiLU(),nn.Linear(64,1))
        self.local=nn.Sequential(block(40,24),block(24,16),
            nn.Conv2d(16,16,(3,11),padding=(1,5)),nn.SiLU(),nn.Conv2d(16,1,1))
    def occupancy(self,x):
        # Same relative status strip for every screenshot, including five-slot layouts.
        return self.context(x[:,:18,96:164].permute(0,3,1,2).float()/127.5-1).flatten()
    def likelihood(self,x,fine):
        a=self.occupancy(x).sigmoid()
        b=self.local(fine[:,:40]).flatten(1).sigmoid()
        return a[:,None]*b

class VisualPolicy(nn.Module):
    def __init__(self,base,risk):
        super().__init__()
        self.base=base
        self.risk=risk
    @torch.inference_mode()
    def sample(self,x,q=None):
        net=self.base.net
        fine,mid,vision=split(net,x,None)
        # Score each proposal by its geometric prior, context rank and predicted action success.
        a,xy,score,patches,pixels=propose(net,x,None,(fine,mid,vision))
        r=self.risk.likelihood(x,fine)
        predicted=F.grid_sample(r.view(-1,1,54,96),xy[:,:,:2].unsqueeze(2)*2-1,
                                align_corners=False)[:,0,:,0]
        log_ok=(1-predicted).clamp_min(1e-6).log()
        merit=score+self.base.amount*self.base.judge(a,xy,score,patches,pixels)+log_ok
        pick=merit.argmax(1)
        return integrate(net,a,xy[torch.arange(len(x)),pick],16)

def train(base):
    torch.manual_seed(918)
    labels_train=labels('train')['labels'].cuda()
    full,px,py,_,slots=labels_train.T
    # Full-inventory supervision comes from every screen, including non-reward scenes.
    bag=[]
    for x,q,y in stream('train'):bag.append(x)
    images=torch.cat(bag)
    del bag
    valid=(full>=0)
    has_offer=px>=0
    classes=[torch.where(valid&(full==1))[0],torch.where(valid&(full==0))[0]]
    rewards=torch.where(has_offer)[0]
    print('full,free,offer',len(classes[0]),len(classes[1]),len(rewards),flush=True)
    assert all(len(k)>0 for k in classes)
    risk=Risk().cuda().train()
    opt=torch.optim.AdamW(risk.parameters(),lr=.002,weight_decay=.005)
    net=base.net
    def choose(pool,n):return pool[torch.randint(len(pool),(n,),device='cuda')]
    strip=images[:,:18,96:164].contiguous().cuda()
    for i in range(650):
        opt.param_groups[0]['lr']=.002*(.1+.9*math.cos(math.pi*i/1300)**2)
        ix=torch.cat([choose(c,48) for c in classes])
        binary=risk.context(strip[ix].permute(0,3,1,2).float()/127.5-1).flatten()
        cls=F.binary_cross_entropy_with_logits(binary,full[ix].float())
        loss=cls
        if i%2==0:
            j=torch.cat([choose(rewards,16),torch.randint(len(images),(32,),device='cuda')])
            x=images[j.cpu()].cuda()
            with torch.no_grad():v=net.rgb(x.permute(0,3,1,2).float()/127.5-1)
            logits=risk.local(v).flatten(1)
            diff=(net.grid[None]*net.grid.new_tensor([1920,1080])-labels_train[j,None,1:3])
            mask=(diff.norm(dim=-1)<=44).float()
            loss=loss+F.binary_cross_entropy_with_logits(logits,mask,pos_weight=logits.new_tensor(120.))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(risk.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if i%200==0:print('step',i,float(loss.detach()),flush=True)
    risk.eval()
    save(LAB/'risk.pt',risk)
    return risk

def near(pred,loc):
    idx=(pred[:,:,2]>=.5).argmax(1)
    pt=pred[np.arange(len(pred)),idx,:2]*[1920,1080]
    return np.linalg.norm(pt-loc,axis=1)<=48

@torch.no_grad()
def check(policy,name):
    ds=data(name)
    meta=labels(name)['labels'].numpy()
    full,px,py,chosen,nslots=meta.T
    predict=torch.cat([policy.risk.occupancy(x) for x in ds[0].split(64)]).cpu().numpy()>0
    pos=full==1
    neg=full==0
    target=pos&(px>=0)
    control=chosen==1
    stats=dict(n_full=int(pos.sum()),tp=int((predict&pos).sum()),n_free=int(neg.sum()),fp=int((predict&neg).sum()),
               full_offers=int(target.sum()),take_offers=int(control.sum()))
    for key,net in [('rank',policy.base),('risk',policy)]:
        v,p=measure(net,ds)
        hit=near(p,meta[:,1:3])
        stats[key]=dict(hit=v['hit'],rejected=v['rejected'],clicked_when_full=int(hit[target].sum()),
                        correct_pickup=int(hit[control].sum()),drags=v['drag_hit'])
    print(name,stats,flush=True)
    return stats

@torch.no_grad()
def stalls(policy):
    tests=[]
    for p in sorted((DATA/'flow-pilot').glob('batch-*/*/ended')):
        if p.read_text().strip()!='unchanged':continue
        paths=[]
        clicks=[]
        for a in sorted(p.parent.glob('*.ack'))[-6:]:
            lines=a.with_suffix('.state').read_text().splitlines()
            loc={t[0]:list(map(int,t[1:])) for line in lines if len(t:=line.split())==3}
            if 'reward:PotionReward' not in loc or not any(k.startswith('NProceedButton:') for k in loc):continue
            if any(k.startswith('card:') for k in loc):continue
            filled=sum(k.startswith('NPotion:') and v[1]<80 for k,v in loc.items())
            if filled!=sum(k.startswith('NPotionHolder:') and v[1]<80 for k,v in loc.items()) or filled<3:continue
            paths.append(a)
            clicks.append(loc['reward:PotionReward'])
        if not paths:continue
        images=[]
        for a in paths:
            with Image.open(a.with_suffix('.png')) as im:images.append(small(im))
        x=torch.tensor(np.stack(images),device='cuda')
        row=dict(batch=p.parent.parent.name,seed=p.parent.name,n=len(x))
        for key,net in [('rank',policy.base),('risk',policy)]:
            pred=net.sample(x,None).cpu().numpy()
            row[key]=int(near(pred,np.array(clicks)).sum())
        tests.append(row)
    print(tests,flush=True)
    return tests

if __name__=='__main__':
    setup()
    base=load(LAB/'rank.student.pt')
    risk=train(base)
    policy=VisualPolicy(base,risk).eval()
    report=dict(params=sum(a.numel() for a in risk.parameters()),model=sha(LAB/'risk.pt'))
    for name in ['val','test']:
        report[name]=check(policy,name)
        write(LAB/'affordance.json',report)
    report['stalls']=stalls(policy)
    write(LAB/'affordance.json',report)
