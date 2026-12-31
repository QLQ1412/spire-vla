"""Local max-margin reranking. Fit on actual returns and frozen visual proposals only."""
import torch
from torch.nn import functional as F
from sts2_bbm import gestures

def distance(points,point):
    return ((points[..., -4:]-point[-4:]).reshape(-1,2,2)*points.new_tensor([960,540])).norm(dim=-1).amax(-1)

def first_choice(trace,branch):
    # Shared actions can have slightly different visual embeddings with animations.
    for i,(a,b) in enumerate(zip(trace,branch)):
        h,f,p,_,idx=a
        hh,ff,pp,_,selected=b
        u,v=f[0,int(idx)],ff[0,int(selected)]
        if distance(u,v).item()<50:continue
        if not (gestures(u) and gestures(v)) or F.cosine_similarity(h,hh).item()<.96:break
        def match(points,prior,goal):
            d=distance(points[0],goal)
            sim=F.cosine_similarity(points[0,:,:96],goal[None,:96])
            eligible=(sim>.94)&(d<48)&(prior[0]>-100)&gestures(points[0])
            if eligible.any():return int(d.masked_fill(~eligible,1e4).argmin())
        alt=match(f,p,v)
        other=match(ff,pp,u)
        if alt is not None and other is not None and alt!=int(idx) and other!=int(selected):
            return i,alt
        break

@torch.no_grad()
def fit_local(head,trace,before,groups,trials,*,max_gap=1.55):
    """One independent correction per probe. No information from later nodes."""
    if not trace or before['reason'] not in ('death','map_return'):return None
    if not before.get('entry') or before['entry']['room']!='CombatRoom':return None
    bucket={}
    for group,trial in zip(groups,trials,strict=True):
        if trial['entry']!=before['entry'] or trial['hp_in']!=before['hp_in'] or trial['floor']!=before['floor']:continue
        key=first_choice(trace,group)
        if key is not None:bucket.setdefault(key,[]).append(trial)
    choices=[]
    for (i,alt),outcomes in bucket.items():
        if any(not r['returned'] for r in outcomes):continue
        gain=min(t['reward'] for t in outcomes)-before['reward']
        if gain<4:continue
        h,f,p,_,idx=trace[i]
        a=int(idx)
        dev=next(head.parameters()).device
        score=p+head(h.to(dev),f.to(dev)).cpu()
        if int(score.argmax())!=a:continue
        gap=float(score[0,a]-score[0,alt])
        # Closed form minimum norm update on a single normalized kernel feature.
        # Reject large jumps. Never turn an invalid proposal into a valid one.
        if gap>max_gap:continue
        alpha=gap+.45
        merit=min(gain,25)+2*len(outcomes)-3*gap
        row=(F.normalize(h)[0],f[0,a],f[0,alt],torch.tensor(alpha))
        info=dict(frame=i+1,gap=gap,gain=gain,support=len(outcomes),coefficient=alpha)
        choices.append((merit,[v[None].cpu().clone() for v in row],info))
    if choices:
        _,store,info=max(choices,key=lambda item:item[0])
        return store,info

@torch.no_grad()
def propose_local(head,trace,before,groups,trials):
    """For an otherwise fatal encounter, screen stronger corrections on both traces."""
    normal=fit_local(head,trace,before,groups,trials)
    if normal or before['reason']!='death':return normal
    candidate=fit_local(head,trace,before,groups,trials,max_gap=2.4)
    if not candidate:return None
    store,info=candidate
    device=next(head.parameters()).device
    def changes(rows):
        mem=MemoryRank(store)
        for h,f,p,_,_ in rows:
            mem(h,f,p,head(h.to(device),f.to(device)).cpu())
        return mem.switches
    target=changes(trace)
    if not target or target[0]['step']!=info['frame']:return None
    matches=0
    for branch,trial in zip(groups,trials,strict=True):
        if not trial['returned'] or trial['entry']!=before['entry']:continue
        match=first_choice(trace,branch)
        if match!=(info['frame']-1,target[0]['new']):continue
        replay=changes(branch)
        if not replay or replay[0]['step']!=info['frame'] or replay[0]['quality']<.985:return None
        if replay[0]['new']!=int(branch[info['frame']-1][4]):return None
        matches+=1
    if not matches:return None
    return store,dict(info,matched_winners=matches)

class MemoryRank:
    def __init__(self,store=None):
        # Legacy entries keep their original similarity and boost rules.
        if store and len(store)==4:
            store=[*store,torch.zeros_like(store[3],dtype=torch.bool)]
        self.store=store
        self.probe=False
        self.cache=None
        self.reset()
    def reset(self):
        self.used=set()
        self.calls=0
        self.changed=0
        self.switches=[]
    def merged(self,extra,*,probe=False):
        merged=MemoryRank(extra)
        if self.store:
            merged=MemoryRank([torch.cat([a,b])[-48:].clone() for a,b in zip(self.store,merged.store,strict=True)])
        merged.probe=probe
        return merged
    def reject_frame(self):
        """No mouse input was sent for this inference. Roll back only this call."""
        if self.switches and self.switches[-1]['step']==self.calls:
            self.used.remove(self.switches.pop()['key'])
            self.changed-=1
        self.calls-=1
    @torch.no_grad()
    def __call__(self,h,f,p,delta):
        self.calls+=1
        if not self.store:return p
        if self.cache is None or self.cache[0].device!=h.device:
            self.cache=[a.to(h.device) for a in self.store]
        keys,losers,winners,alpha,paired=self.cache
        z=(p+delta)[0]
        a=int(z.argmax())
        valid=gestures(f)[0]&(p[0]>-100)
        if not valid[a] or valid.sum()<2:return p
        sim=keys@F.normalize(h)[0]
        context=F.cosine_similarity(losers[:,:96],f[0,a,:96])
        near=distance(losers,f[0,a])
        alt=F.normalize(winners[:,:96])@F.normalize(f[0,:,:96]).T
        diff=(winners[:,None,-4:]-f[0,None,:,-4:]).reshape(len(keys),-1,2,2)
        dist=(diff*winners.new_tensor([960,540])).norm(dim=-1).amax(-1)
        affinity,j=(alt-.0006*dist).masked_fill(~valid|(dist>55),-2).max(1)
        standard=(sim>.965)&(context>.94)&(near<55)&(affinity>.94)
        # Both card patches AND both gestures must independently agree. An
        # animated background can alter global context and reorder proposals.
        close=(sim>.80)&(context>.965)&(near<14)&(affinity>.965)&(dist.gather(1,j[:,None])[:,0]<14)
        eligible=torch.where(paired,close,standard)&(j!=a)
        if self.used:eligible[list(self.used)]=False
        if not eligible.any():return p
        quality=(sim+context+affinity)/3
        i=int(quality.masked_fill(~eligible,-2).argmax())
        target=int(j[i])
        boost=alpha[i]*torch.exp((quality[i]-1).clamp(max=0)*6)
        if paired[i]:
            # A controlled counterfactual asks what happens IF the alternative
            # wins. In regular play never exceed the verified logit shift.
            boost=z[a]-z[target]+.15
            if not (self.probe and i==len(keys)-1):boost=torch.minimum(boost,alpha[i])
        if z[target]+boost<=z[a]:return p
        # Do not reuse on a stalled screen. Consume only when a switch is proposed.
        self.used.add(i)
        self.changed+=1
        self.switches.append(dict(step=self.calls,key=i,old=a,new=target,quality=float(quality[i]),boost=float(boost)))
        out=p.clone()
        out[0,target]+=boost
        return out
