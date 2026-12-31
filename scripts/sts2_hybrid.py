"""A learned sparse visual correction for a frozen Qwen mouse policy."""
import torch,json,math,hashlib
from torch import nn
from torch.nn import functional as F
from PIL import Image
import numpy as np
from sts2_lab import LAB,BASE,setup,teacher,split,integrate,stream,save,write,sha,block,data
from sts2_lab_rank import propose
from sts2_lab_temporal import Change,predecessor
from sts2_lab_affordance import Risk
from sts2_unified_cache import small,read,DATA
from sts2_map import selected as map_model
from sts2_unified import endpoints
from sts2_mouse_infer import steady_click,decode

class Specialist(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(block(6,16,2),block(16,24,2),block(24,32,2),
                nn.AdaptiveAvgPool2d((5,9)),nn.Flatten(),nn.Dropout(.18),nn.Linear(32*5*9,64),
                nn.SiLU(),nn.Linear(64,5))
        self.positions=nn.Parameter(torch.zeros(3,2))
    def forward(self,x):
        return self.net(x.permute(0,3,1,2).float()/127.5-1)

class Calibrated(Specialist):
    """Keep the general expert fixed. Calibrate the return-to-rewards prediction."""
    def __init__(self):
        super().__init__()
        self.page=nn.Sequential(block(3,12,2),block(12,24,2),block(24,24,2),
            nn.AdaptiveAvgPool2d((4,6)),nn.Flatten(),nn.Linear(576,1))
    def forward(self,x):
        logits=super().forward(x)
        support=self.page(x[:,:,:,:3].permute(0,3,1,2).float()/127.5-1)
        # Transfer the unsupported probability to the original policy, preserving
        # probability mass instead of boosting unrelated rare action classes.
        fallback=torch.logaddexp(logits[:,:1],logits[:,3:4]+F.logsigmoid(-support))
        return torch.cat([fallback,logits[:,1:3],logits[:,3:4]+F.logsigmoid(support),logits[:,4:]],1)

def frames():
    for d in sorted((LAB/'rare').glob('*/*')):
        for p in sorted(d.glob('*.state')):
            lines=p.read_text().splitlines()
            pts={a[0]:list(map(int,a[1:])) for l in lines[1:] if len(a:=l.split())==3}
            ct=next((k for k in pts if k.endswith('I_CAN_TAKE_THEM.options.FIGHT')),None)
            confirm='NConfirmButton:SelectModeConfirmButton'
            with Image.open(p.with_suffix('.png')) as im:x=torch.from_numpy(small(im))
            y=1 if ct else 2 if confirm in pts else 0
            yield d.parent.name,d.name,p.stem,x,y,pts.get(ct or confirm,[0,0]),pts

def shrink(x):return F.avg_pool2d(x.permute(0,3,1,2).float(),3,3).permute(0,2,3,1).byte()
def fit(hard_negatives=False):
    torch.manual_seed(2027)
    rows=[r for r in frames() if r[4] and r[0] in ('639338750426313278','639338772179683518','639338674801673112')]
    pos=shrink(torch.stack([r[3] for r in rows]).cuda())
    y=torch.tensor([r[4] for r in rows],device='cuda')
    loc=torch.tensor([r[5] for r in rows],device='cuda')/pos.new_tensor([1920,1080],dtype=torch.float)
    neg=torch.cat([shrink(x.cuda()) for x,_,_ in stream('train')])
    train=read('train')
    idx=predecessor(train)
    commands=[(DATA/r['image']).with_suffix('.cmd').read_text().split()[1] for r in train]
    tags=torch.tensor([4 if k.startswith('map:') else 3 if k.startswith('NProceedButton:') and
        j>=0 and commands[j].startswith(('card:','NCardRewardAlternativeButton:')) else 0
        for k,j in zip(commands,idx.tolist())],device='cuda')
    returns=torch.where(tags==3)[0]
    events=torch.tensor([i for i,k in enumerate(commands) if k=='event:PROCEED'],device='cuda')
    skipped=torch.tensor([i for i in returns.tolist() if commands[int(idx[i])].startswith('NCardRewardAlternativeButton:')],device='cuda')
    coords=torch.tensor([train[i]['action'][-1][:2] for i in returns.tolist()],device='cuda')
    previous=neg[idx].clone()
    previous[idx<0]=0
    assert set(y.tolist())=={1,2}
    print('examples',len(pos),len(neg),flush=True)
    m=Specialist().cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.002)
    with torch.no_grad():
        m.positions.copy_(torch.stack([loc[y==1].mean(0),loc[y==2].mean(0),coords.median(0).values]))
    for i in range(620):
        a=torch.randint(len(y),(12,),device='cuda')
        b=torch.cat([torch.randint(len(neg),(80,),device='cuda'),skipped[torch.randint(len(skipped),(4,),device='cuda')]])
        if hard_negatives:
            b[:6]=events[torch.randint(len(events),(6,),device='cuda')]
        x=torch.cat([torch.cat([pos[a],neg[b]]),torch.cat([pos[a],previous[b]])],-1).float()
        x[:6,:,:,3:]=neg[b[:6]].float()
        if hard_negatives:
            x[12:18,:,:,3:]=previous[returns[torch.randint(len(returns),(6,),device='cuda')]].float()
        x=x*torch.empty(len(x),1,1,1,device='cuda').uniform_(.8,1.17)+torch.randn_like(x)*2
        target=torch.cat([y[a],tags[b]])
        pred=m(x)
        loss=F.cross_entropy(pred,target)+100*F.mse_loss(m.positions[y[a]-1],loc[a])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if i%100==0:print(i,loss.item(),flush=True)
    m.eval()
    with torch.no_grad():
        print(m.positions,flush=True)
    save(LAB/('specialist-neg.pt' if hard_negatives else 'specialist.pt'),m)

class Hybrid(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.base=base
        self.risk=Risk().cuda()
        self.map=map_model()
        self.special=Specialist().cuda()
        self.reset()
    def reset(self):
        self.prev=None
        self.recent=[]
        self.retries=0
    @torch.inference_mode()
    def step(self,x,q,last,online=False):
        net=self.base
        fields=split(net,x,q)
        h,local_xy,prior,local,_=propose(net,x,q,fields)
        likelihood=self.risk.likelihood(x,fields[0])
        fail=F.grid_sample(likelihood.view(-1,1,54,96),local_xy[:,:,:2].unsqueeze(2)*2-1,align_corners=False)[:,0,:,0]
        adjusted=prior+(1-fail).clamp_min(1e-6).log()
        winner=local_xy[torch.arange(len(x),device=x.device),adjusted.argmax(1)]
        current=shrink(x)
        outcomes=self.special(torch.cat([current,last],-1))
        thumb=F.interpolate(x.permute(0,3,1,2).float(),(144,256),mode='bilinear',align_corners=False,antialias=True).permute(0,2,3,1)
        map_xy,_=self.map.refine(thumb,winner[:,:2])
        alternatives=self.special.positions.repeat(1,2).expand(len(x),-1,-1)
        gestures=torch.cat([winner[:,None],alternatives,map_xy.repeat(1,2)[:,None]],1)
        target=gestures[torch.arange(len(x),device=x.device),outcomes.argmax(1)]
        if online and hasattr(self,'cycle_threshold'):
            target=self.retry(current,target,local_xy,adjusted,fail,outcomes.argmax(1))
        return integrate(net,h,target,16),current,outcomes.argmax(1)

    def retry(self,current,target,xy,adjusted,fail,kind):
        # Compare model proposals and screenshots only, never simulator state or input events.
        from sts2_lab_recurrence import same
        if len(self.recent)>=2 and int(kind)==0:
            past,gestures=map(torch.cat,zip(*self.recent))
            near=same(current,past)<self.cycle_threshold
            scale=target.new_tensor([1920,1080])
            def matches(proposals):
                diff=(proposals[:,None]-gestures).reshape(len(proposals),len(gestures),2,2)
                return ((diff*scale).norm(dim=-1).amax(2)<62)&near
            if int(matches(target).sum())>=2:
                options=xy[0]
                # Preserve top-bar protection and avoid repeating a failed inventory click.
                safe=(options[:,1]>.12)&(options[:,3]>.12)&(fail[0]<.5)&(adjusted[0]>-6.5)
                allowed=safe&~matches(options).any(1)
                if bool(allowed.any()):
                    target=options[adjusted[0].masked_fill(~allowed,-1e5).argmax()][None]
                    self.retries+=1
        self.recent=(self.recent+[(current.clone(),target.clone())])[-6:]
        return target
    @torch.inference_mode()
    def sample(self,x,q):
        assert len(x)==1
        y,self.prev,_=self.step(x,q,self.prev if self.prev is not None else torch.zeros_like(shrink(x)),online=True)
        return y

def load(path):
    st=torch.load(path,map_location='cpu',weights_only=True)
    net=Hybrid(teacher())
    if 'cycle_threshold' in st:net.register_buffer('cycle_threshold',torch.tensor(6.,device='cuda'))
    if any(k.startswith('special.page.') for k in st):net.special=Calibrated().cuda()
    net.load_state_dict(st,strict=True)
    return net.eval().requires_grad_(False)

def predictor(path):
    from sts2_combat_grpo import vision
    embed=vision()
    net=load(path)
    @torch.inference_mode()
    def predict(image):return steady_click(net.sample(*embed(image))[0].cpu().numpy())
    predict.weights=sha(path)
    predict.reset=net.reset
    return predict

@torch.no_grad()
def verify(model,name):
    x,q,y=data(name)
    prev=predecessor(read(name))
    hs=torch.cat([shrink(a) for a in x.split(24)])
    last=hs[prev];last[prev<0]=0
    parts=[model.step(a,b,c) for a,b,c in zip(x.split(20),q.split(20),last.split(20))]
    pred=torch.cat([a[0] for a in parts]).cpu().numpy()
    pred=np.stack([steady_click(a) for a in pred])
    pts=np.stack([pred[np.arange(len(x)),(pred[:,:,2]>=.5).argmax(1),:2],pred[:,-1,:2]],1)
    valid=np.array(['rejected' not in decode(a,(0,0,1920,1080)) for a in pred])
    hit=np.linalg.norm((pts-endpoints(y).reshape(-1,2,2).cpu().numpy())*[1920,1080],axis=2).max(1)<=64
    drag=(y[:,-1,:2]-endpoints(y)[:,:2]).norm(dim=-1).cpu().numpy()>.15
    return dict(n=len(x),hit=int((hit&valid).sum()),rejected=int((~valid).sum()),drag_hit=int((hit&valid&drag).sum()),
                activations=int((torch.cat([a[2] for a in parts])!=0).sum()))

@torch.no_grad()
def diagnostics(model):
    from sts2_unified_cache import project,projection,encoder,read_rgb
    embed=encoder('cuda')
    proj=projection()
    prev=None
    results={}
    for batch,seed,stem,x,y,loc,pts in frames():
        if batch!=prev:model.reset()
        p=LAB/'rare'/batch/seed/(stem+'.png')
        with Image.open(p) as im:q=project(embed([read_rgb(im)]),proj).half()
        a=model.sample(x[None].cuda(),q)[0].cpu().numpy()
        motion=decode(steady_click(a),(0,0,1920,1080))
        pt=next(([e['x'],e['y']] for e in motion['events'] if e['kind']=='down'),[-1,-1])
        nearest=next((k for k,v in pts.items() if np.linalg.norm(np.array(pt)-v)<48 and k.startswith(
            ('event:','NConfirmButton:','NProceedButton:','reward:','map:','NCardRewardAlternativeButton:'))),None)
        results.setdefault(batch,[]).append(dict(frame=stem,down=pt,near=nearest))
        prev=batch
    print({k:[a['down'] for a in v] for k,v in results.items()},flush=True)
    return results

def run():
    setup()
    fit()
    m=Hybrid(teacher())
    for module,key in [(m.risk,'risk'),(m.special,'specialist')]:
        module.load_state_dict(torch.load(LAB/(key+'.pt'),map_location='cpu',weights_only=True))
    m.eval()
    file=LAB/'context.hybrid.pt'
    save(file,m)
    m=load(file)
    report=dict(sha=sha(file),frozen=sha(BASE),new_parameters=sum(p.numel() for a in [m.risk,m.map,m.special] for p in a.parameters()))
    for name in ('val','test'):
        report[name]=verify(m,name)
        print(name,report[name],flush=True)
        write(LAB/'hybrid.json',report)
    torch.cuda.empty_cache()
    report['diagnostics']=diagnostics(m)
    write(LAB/'hybrid.json',report)

if __name__=='__main__':run()
