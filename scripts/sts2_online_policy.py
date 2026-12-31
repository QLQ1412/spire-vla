"""Mouse-only actor. Its only observation argument is an RGB image path."""
import json,math,copy
import torch
from torch import nn
from torch.nn import functional as F
from sts2_frame import open_frame
from sts2_lab import LAB,sha,split,integrate
from sts2_lab_switch import gate
from sts2_lab_rank import propose
from sts2_lab_recurrence import same
from sts2_lab_runtime import load as student
from sts2_hybrid import load,shrink
from sts2_unified_cache import small,encoder,projection,project,read_rgb
from sts2_mouse_infer import steady_click,decode

class Delta(nn.Module):
    """Residual action logits on frozen visual proposals. Exactly zero at startup."""
    def __init__(self):
        super().__init__()
        self.local=nn.Linear(100,64)
        self.context=nn.Linear(160,64)
        self.out=nn.Linear(64,1,bias=False)
        nn.init.zeros_(self.out.weight)
    def forward(self,h,features):
        z=self.local(features)*torch.sigmoid(self.context(h)[:,None])
        return 3*torch.tanh(self.out(F.silu(z)).squeeze(-1))

def distribution(model,h,features,prior):
    return ((prior+model(h,features))/1.3).log_softmax(-1)

@torch.no_grad()
def remember(head,bank,rows):
    # Archive only uncertain decisions. The targets are post-update predictions,
    # never treated as fresh policy-gradient data.
    device=next(head.parameters()).device
    h,f,p=[torch.cat(a).to(device) for a in list(zip(*rows))[:3]]
    lp=distribution(head,h,f,p)
    entropy=-(lp.exp()*lp).sum(-1)
    idx=entropy.topk(min(len(rows),16)).indices
    idx=idx[entropy[idx]>.08]
    if not len(idx):return bank
    new=[a[idx].cpu() for a in (h,f,p,lp)]
    if not bank:return new
    return [torch.cat([a,b])[-256:].clone() for a,b in zip(bank,new)]

def entropy_weights(old,owner,fraction):
    """Keep the most uncertain decisions per branch, preserving equal branch mass."""
    if not 0<fraction<=1:raise ValueError('entropy fraction')
    size=owner.bincount()
    weights=1/size[owner].float()/len(size)
    if fraction==1:return weights
    entropy=-(old.exp()*old).sum(-1)
    for i,n in enumerate(size.tolist()):
        mask=owner==i
        threshold=entropy[mask].topk(math.ceil(n*fraction)).values[-1]
        keep=entropy[mask]>=threshold
        weights[mask]=keep.float()/keep.sum()/len(size)
    return weights

def update(head,groups,rewards,bank=None,*,backtrack=True,pairs=None,entropy_fraction=1.,steps=None,fork_fraction=0.):
    # One weight per rollout. Do not let long, stuck trajectories dominate.
    if len(groups)!=len(rewards) or len(groups)<2:raise ValueError('Incomplete GRPO group')
    if not all(groups):return dict(skipped='empty branch')
    device=next(head.parameters()).device
    r=torch.tensor(rewards,dtype=torch.float,device=device)
    if not torch.isfinite(r).all():raise ValueError('Nonfinite rewards')
    if r.std(unbiased=False)<1e-5:return dict(skipped='identical rewards')
    adv=(r-r.mean())/r.std(unbiased=False)
    owner=torch.tensor([i for i,g in enumerate(groups) for row in g],device=device)
    trust_weights=1/owner.bincount()[owner].float()/len(groups)
    h,f,prior,old,action=map(torch.cat,zip(*(row for g in groups for row in g)))
    h,f,prior,old,action=[x.to(device).clone() for x in (h,f,prior,old,action)]
    old_lp=old.gather(1,action[:,None]).flatten()
    weights=entropy_weights(old,owner,entropy_fraction)
    if pairs:
        from sts2_online_rank import build_preference
        margin,importance=build_preference(pairs,device)
        reference=margin(old)
    orig=copy.deepcopy(head.state_dict())
    if bank:
        bh,bf,bp,anchor=[v.to(device) for v in bank]
    def retention():
        if not bank:return h.new_zeros(())
        return (anchor.exp()*(anchor-distribution(head,bh,bf,bp))).sum(-1).mean()
    with torch.no_grad():before=float(retention())
    opt=torch.optim.AdamW(head.parameters(),lr=0.0015,weight_decay=0.)
    a=adv[owner]
    fork_count=0
    if fork_fraction:
        from sts2_fork_credit import allocate
        if entropy_fraction!=1 or pairs:raise ValueError('Use a single credit assignment method')
        a,fork_count=allocate(groups,rewards,weights,a,fork_fraction)
    def forward():
        lp=distribution(head,h,f,prior)
        diff=lp.gather(1,action[:,None]).flatten()-old_lp
        kl=((old.exp()*(old-lp)).sum(-1)*trust_weights).sum()
        return diff,kl,lp
    with torch.no_grad():
        if (distribution(head,h,f,prior)-old).abs().max()>0.002:raise ValueError('Off-policy replay')
    if steps is None:steps=8 if pairs else 2
    if not isinstance(steps,int) or not 1<=steps<=64:raise ValueError('Invalid optimizer step count')
    for _ in range(steps):
        diff,kl,lp=forward()
        ratio=diff.exp()
        loss=-(weights*torch.minimum(ratio*a,ratio.clamp(.8,1.2)*a)).sum()+.02*kl+.5*retention()
        if pairs:
            loss=loss+.08*(importance*F.softplus(reference-margin(lp))).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    with torch.no_grad():
        proposal=copy.deepcopy(head.state_dict())
        limit=min(before+.002,max(.01,before)) if backtrack else before+.002
        info=dict(advantage=adv.tolist(),samples=len(owner),replay=len(bank[0]) if bank else 0,
                  old_kl_before=before,old_kl_after=before,step_scale=0.)
        if fork_fraction:info.update(credit_pairs=fork_count,fork_fraction=fork_fraction)
        for scale in ((1.,.5,.25,.125,.0625,.03125) if backtrack else (1.,)):
            if scale!=1.:
                head.load_state_dict({k:v.lerp(proposal[k],scale) for k,v in orig.items()})
            diff,kl,lp=forward()
            gain=float((weights*a*diff).sum())
            after=float(retention())
            if pairs:
                shift=float(((margin(lp)-reference)*importance).sum())
                if not 0<shift<=1.:continue
                info.update(preference_gain=shift)
            if math.isfinite(gain) and gain>0 and -1e-6<=float(kl)<.02 and after<=limit:
                info.update(kl=float(kl),gain=gain,old_kl_after=after,step_scale=scale)
                return info
        head.load_state_dict(orig)
        info['skipped']='trust region'
        return info

class Proposals:
    def __init__(self,m):
        self.m=m
        self.input=torch.zeros(1,216,384,3,dtype=torch.uint8,device='cuda')
        side=torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(5):self.call()
        torch.cuda.current_stream().wait_stream(side)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):self.outputs=self.call()
    def call(self):
        fields=split(self.m.net,self.input,None)
        self.prefix=fields[:2]
        z=propose(self.m.net,self.input,None,fields)
        return z[0],z[1],z[2]+self.m.amount*self.m.judge(*z),z[3]
    def compatible(self,base):
        a=self.m.net.state_dict()
        b=base.state_dict()
        return all(torch.equal(v,b[k]) for k,v in a.items() if k=='grid' or k.startswith(('rgb.','mid.')))
    def extend(self,base,q):
        # Graph-owned tensors are valid only until the next frame. Actor is serial.
        return (*self.prefix,base.qwen(q.permute(0,3,1,2).float()))
    def __call__(self,x):
        self.input.copy_(x)
        self.graph.replay()
        return tuple(a.clone() for a in self.outputs)

class Actor:
    def __init__(self,advisor=None,recovery=None,*,static=False):
        self.advisor=advisor
        self.recovery=recovery
        self.recovery_stats=dict(detected=0,proposed=0,chosen=0)
        self.rank_memory=None
        cfg=json.loads((LAB/'switch.policy.json').read_bytes())
        for key in ('cheap','heavy'):
            if sha(LAB/cfg[key])!=cfg[key+'_sha']:raise ValueError('Weights changed')
        self.threshold=cfg['threshold']
        self.small=student(LAB/cfg['cheap'])
        self.large=load(LAB/cfg['heavy'])
        self.qwen=encoder('cuda',static=static)
        self.proj=projection()
        self.head=Delta().cuda()
        self.fast=0
        with torch.inference_mode():self.cheap=Proposals(self.small)
        self.shared=self.cheap.compatible(self.large.base)
        self.flows={}
        self.static=static
        if static:
            from sts2_online_graph import fixed_flow
            for base in (self.small.net,self.large.base):
                self.flows[base]=fixed_flow(base)

    def reset(self):
        self.large.reset()
        if self.rank_memory is not None:self.rank_memory.reset()
        if self.advisor is not None:self.advisor.reset()

    @torch.inference_mode()
    def act(self,path,explore=False,*,mark=None):
        net=self.large
        with open_frame(path) as im:
            x=torch.from_numpy(small(im))[None].cuda()
            if mark:mark('prepare')
            h,xy,prior,local=self.cheap(x)
            top=prior.topk(2,1)
            win=xy[:,top.indices[0,0]]
            use=bool(gate(win,top.values[:,0]-top.values[:,1],self.threshold))
            current=shrink(x)
            extra=None
            if use and len(net.recent)>=2:
                use=int((same(current,torch.cat([a for a,b in net.recent]))<net.cycle_threshold).sum())<2
            if not use:
                if self.recovery is not None:
                    confidence,point,_,_=self.recovery.locate(current)
                    if confidence.item()>2:
                        self.recovery_stats['detected']+=1
                        from sts2_rest_data import region
                        utility=self.recovery.value(torch.from_numpy(region(im))[None].cuda())
                        if utility.sigmoid().item()>.65:
                            extra=(point,utility.clamp(.6,2.5))
                            self.recovery_stats['proposed']+=1
                picture=read_rgb(im)
                if mark:mark('route_and_resize')
                q=project(self.qwen([picture]),self.proj).half()
                if mark:mark('encoder')
            elif mark:mark('route_and_resize')
        if use:
            base=self.small.net
            self.fast+=1
        else:
            base=net.base
            fields=self.cheap.extend(base,q) if self.shared else split(base,x,q)
            h,xy,prior,local,_=propose(base,x,q,fields,extra_click=extra)
            risk=net.risk.likelihood(x,fields[0])
            fail=F.grid_sample(risk.view(-1,1,54,96),xy[:,:,:2].unsqueeze(2)*2-1,align_corners=False)[:,0,:,0]
            prior=prior+(1-fail).clamp_min(1e-6).log()
            win=xy[:,prior.argmax(1)[0]]
            last=net.prev if net.prev is not None else torch.zeros_like(current)
            kind=int(net.special(torch.cat([current,last],-1)).argmax(1))
            if kind:
                if kind==4:
                    thumb=F.interpolate(x.permute(0,3,1,2).float(),(144,256),mode='bilinear',align_corners=False,antialias=True).permute(0,2,3,1)
                    win=net.map.refine(thumb,win[:,:2])[0].repeat(1,2)
                else:win=net.special.positions[kind-1].repeat(1,2)
                xy=xy.clone()
                xy[:,0]=win
                prior=prior-prior.amax(1,keepdim=True)
                prior[:,0]=2.
        prior=prior-prior.amax(1,keepdim=True)
        valid=(xy[:,:,1]>=.12)&(xy[:,:,3]>=.12)&(prior>=-5.5)
        if not use:valid&=fail<.8
        if len(net.recent)>=2:
            past,gestures=map(torch.cat,zip(*net.recent))
            delta=(xy[0,:,None]-gestures).view(5,-1,2,2)*xy.new_tensor([1920,1080])
            repeated=((delta.norm(dim=-1).amax(-1)<62)&(same(current,past)<net.cycle_threshold)).sum(1)
            if (valid&(repeated<2)).any():valid&=repeated<2
        if not valid.any():
            if self.advisor is not None:self.advisor.reset()
            return None,None
        prior=prior.masked_fill(~valid,-1e4)
        features=torch.cat([F.layer_norm(local,(96,)),xy*2-1],-1)
        if self.advisor is not None:
            # Freeze any guidance into the behaviour prior for exact GRPO replay.
            prior=self.advisor(path,h,features,prior,self.head(h,features))
        patch=False
        if self.rank_memory is not None and self.rank_memory.store:
            previous=prior
            prior=self.rank_memory(h,features,prior,self.head(h,features))
            patch=previous is not prior
        if not patch and getattr(self,'battle',None) is not None and getattr(self,'winner',None) is None:
            # Store the visual correction as part of the actual behaviour prior.
            # A verification candidate replaces the previous slot for its trial.
            z=prior+self.head(h,features)
            prior=prior+(self.battle.scores(h,features,prior,z,threshold=.35)-z)
        lp=distribution(self.head,h,features,prior)
        if not patch and not explore and getattr(self,'winner',None) is not None:
            # Isolated evaluation. Store the original prior for measuring drift.
            z=prior+self.head(h,features)
            lp=(self.winner.scores(h,features,prior,z,threshold=.35)/1.3).log_softmax(-1)
        idx=torch.multinomial(lp.exp(),1).flatten() if explore else lp.argmax(1)
        if extra is not None and idx.item()==4:self.recovery_stats['chosen']+=1
        target=xy[0,idx]
        net.prev=current
        net.recent=(net.recent+[(current,target)])[-6:]
        if mark:mark('selection')
        path16=self.flows[base](h,target) if self.static else integrate(base,h,target,16)
        if mark:mark('flow')
        raw=steady_click(path16[0].cpu().numpy())
        sample=tuple(t.detach().cpu() for t in (h,features,prior,lp,idx))
        check=decode(raw,(0,0,1920,1080))
        if 'rejected' in check or any(e['y']<130 for e in check['events'] if e['kind']!='move'):return None,sample
        return raw.tolist(),sample
