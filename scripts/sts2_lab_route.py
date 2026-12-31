"""Group-split tests for candidate route preferences and pixel-only action selection."""
import json,random,time
import torch
from torch import nn
from torch.nn import functional as F
from sts2_lab import setup,LAB,ROOT,sha,stream,read,write,save,block
from sts2_unified_cache import DATA
from sts2_decision import decode,Verb,Decision
from sts2_execution import resolve
from sts2_map import selected

def dataset(name):
    dest=LAB/(name+'-branches.pt')
    digest=sha(ROOT/('act1-'+name+'.jsonl'))
    if dest.exists():
        c=torch.load(dest,weights_only=True,map_location='cpu')
        if c['source']==digest:return c
    idx=[]
    pts=[]
    target=[]
    seeds=[]
    rows=read(name)
    for i,r in enumerate(rows):
        f=DATA/r['image']
        cmd=f.with_suffix('.cmd').read_text().split()[1]
        if not cmd.startswith('map:'):continue
        lines=f.with_suffix('.state').read_text().splitlines()
        loc={k:[int(x)/1920,int(y)/1080] for k,x,y in map(str.split,lines[1:]) if k.startswith('map:')}
        assert cmd in loc
        soft={k:float(k==cmd) for k in loc}
        if f.with_suffix('.decision').exists():
            payload=json.loads(f.with_suffix('.decision').read_bytes())
            t=decode(payload)
            if t.verb=='TRAVEL' and resolve(t,lines)==cmd:
                distribution={resolve(Decision(t.frame,a,'TRAVEL',t.floor),lines):pr for a,pr in zip(t.frame.actions,payload['probabilities']) if a[0]==Verb.TRAVEL}
                if distribution.keys()==loc.keys() and distribution[cmd]>0:
                    soft={k:distribution[k]/sum(distribution.values()) for k in loc}
        order=[cmd]+[k for k in loc if k!=cmd]
        pts.append([loc[k] for k in order]+[[0.,0.]]*(5-len(loc)))
        target.append([soft[k] for k in order]+[0.]*(5-len(loc)))
        idx.append(i)
        seeds.append((f.parent/'started').read_text().strip())
    which=set(idx)
    values=[]
    start=0
    for x,q,_ in stream(name):
        indices=[i for i in range(len(x)) if i+start in which]
        if indices:values.append((x[indices],q[indices]))
        start+=len(x)
    rgb,v=map(torch.cat,zip(*values))
    obj=dict(x=rgb,q=v,points=torch.tensor(pts),prob=torch.tensor(target),seeds=seeds,source=digest)
    torch.save(obj,dest)
    return obj

def crops(x,points):
    x=x.float().permute(0,3,1,2)/127.5-1
    b,k=points.shape[:2]
    a=torch.linspace(-1,1,32,device=x.device)
    yy,xx=torch.meshgrid(a,a,indexing='ij')
    def extract(w,shift):
        offsets=torch.stack([xx*w/1920,(yy*w-shift)/1080],-1)
        grid=points[:,:,None,None]+offsets
        p=F.grid_sample(x,grid.reshape(b,k*32,32,2)*2-1,padding_mode='border',align_corners=False)
        return p.view(b,3,k,32,32).transpose(1,2)
    return torch.cat([extract(60,0),extract(300,210)],2)

class Route(nn.Module):
    def __init__(self):
        super().__init__()
        self.view=nn.Sequential(block(6,16,2),block(16,24,2),block(24,32,2),block(32,32,2),nn.Flatten(),
                                nn.Linear(128,48),nn.SiLU(),nn.Dropout(.1),nn.Linear(48,1))
    def forward(self,patch):return self.view(patch.flatten(0,1)).view(patch.shape[:2])

def prepare(d):
    points=d['points'].cuda()
    active=points[:,:,0]>0
    patch=torch.cat([crops(x.cuda(),p) for x,p in zip(d['x'].split(32),points.split(32))])
    return patch,active,d['prob'].cuda()

def fit(ds,tr,seed,use_soft):
    torch.manual_seed(seed)
    patch,active,teacher=ds
    net=Route().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    for ep in range(24):
        if ep==17:opt.param_groups[0]['lr']=.00045
        for idx in tr[torch.randperm(len(tr))].split(48):
            aug=patch[idx]
            aug=torch.where(torch.rand((len(idx),1,1,1,1),device='cuda')<.5,aug.flip(4),aug)
            aug=aug+torch.randn_like(aug)*.025
            pred=net(aug).masked_fill(~active[idx],-1e4)
            target=torch.zeros_like(pred)
            target[:,0]=1
            if use_soft:target=.8*teacher[idx]+.2*target
            loss=F.cross_entropy(pred,target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return net.eval()

@torch.inference_mode()
def assess(ds,idx,models):
    patches,valid,teacher=ds
    pred=torch.stack([m(patches[idx]) for m in models]).mean(0)
    pred=pred.masked_fill(~valid[idx],-1e4)
    # The teacher's top choice is stored at index zero. Strict > avoids granting ties.
    return dict(n=len(idx),hit=int((pred[:,0]>pred[:,1:].amax(1)).sum()),random=float((1/valid[idx].float().sum(1)).sum()),
        expected_mass=float(teacher[idx,pred.argmax(1)].sum()))

@torch.inference_mode()
def visible(ds,net,models,alpha):
    from sts2_lab import teacher
    x=ds['x'].cuda()
    q=ds['q'].cuda()
    base=teacher()
    points=ds['points'].cuda()
    mult=(points[:,:,0]>0).sum(1)>1
    # Inference receives no list of game controls, reachable nodes or teacher actions.
    xy=torch.cat([base.visual(a,b)[3] for a,b in zip(x.split(32),q.split(32))])
    result={}
    for a in alpha:
        ans=[]
        for xb,c in zip(x.split(32),xy.split(32)):
            y=F.interpolate(xb.permute(0,3,1,2).float(),(144,256),mode='bilinear',antialias=True).permute(0,2,3,1)
            if a is None:p=c
            elif a==0:p=net.refine(y,c)[0]
            else:
                reach,pref=net.scores(y)
                mask=reach.view(-1,1,36,64)
                maxima=(mask==F.max_pool2d(mask,7,1,3)).flatten(1)
                ids=reach.masked_fill(~maxima,-1e5).topk(5,1).indices
                peak=net.grid[ids]
                dist=((peak[:,:,None]-net.grid)*net.px).norm(dim=-1)
                pos=reach[:,None].masked_fill(dist>52,-1e5).softmax(-1)@net.grid
                patches=crops(xb,pos)
                affinity=torch.stack([m(patches) for m in models]).mean(0)
                strength=reach.gather(1,ids)
                near=((pos-c[:,None])*net.px).norm(dim=-1)<52
                z=(strength+.15*pref.gather(1,ids)+1.0*near+a*affinity).masked_fill(strength<strength[:,:1]-3,-1e5)
                p=pos[torch.arange(len(c)),z.argmax(1)]
            ans.append(p)
        d=((torch.cat(ans)[:,None]-points)*net.px).norm(dim=-1)
        result[str(a)]=dict(n=len(x),multiple=int(mult.sum()),any_reachable=int((d.amin(1)<=52).sum()),
            correct=int((d[:,0]<=52).sum()),multiple_correct=int((d[mult,0]<=52).sum()))
    return result

def run():
    setup()
    d=dataset('train')
    ds=prepare(d)
    seeds=sorted(set(d['seeds']))
    random.Random(39).shuffle(seeds)
    multi=ds[1].sum(1)>1
    report={}
    for mode in ('hard','soft'):
        counts=[]
        for fold in range(5):
            held=torch.tensor([s in seeds[fold::5] for s in d['seeds']],device='cuda')
            m=fit(ds,torch.where(~held & multi)[0],152+fold,mode=='soft')
            counts.append(assess(ds,torch.where(held & multi)[0],[m]))
        report[mode]=dict(folds=counts,total={k:sum(v[k] for v in counts) for k in counts[0]})
        print(mode,report[mode]['total'],flush=True)
    mode=max(('hard','soft'),key=lambda key:report[key]['total']['hit'])
    models=[fit(ds,torch.where(multi)[0],i,mode=='soft') for i in (42,73,137)]
    for i,m in enumerate(models):save(LAB/f'route-{i}.pt',m)
    nav=selected()
    report['mode']=mode
    for name in ('val','test'):
        d=dataset(name)
        split=prepare(d)
        report[name]=dict(oracle_locations=assess(split,torch.where(split[1].sum(1)>1)[0],models))
        scale=[.25,.5,1.,2.] if name=='val' else [report['locked_scale']]
        grid=visible(d,nav,models,[None,0,*scale])
        report[name]['visible']=grid
        if name=='val':
            report['locked_scale']=max(scale,key=lambda a:(grid[str(a)]['any_reachable'],grid[str(a)]['correct'],-a))
        write(LAB/'route.json',report)
        print(name,report[name],flush=True)
if __name__=='__main__':run()
