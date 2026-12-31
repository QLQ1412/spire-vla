"""Bounded comparison of GRPO and visual preference ranking, on recorded proposals."""
import torch
import torch.nn.functional as F
from sts2_bbm import gestures

def pack(groups):
    # Avoid saving views of an entire GPU storage. Keep CPU tensors only.
    return [[torch.cat(t).detach().cpu().clone() for t in zip(*rows)] for rows in groups]

def unpack(packed):
    return [list(zip(*(x.split(1) for x in group))) for group in packed]

@torch.no_grad()
def comparison(head,rows):
    """Count actual changes of selected actions on frozen, previously seen frames."""
    if not rows:return dict(frames=0,changes=0,drags=0)
    h,f,p,old,_=pack([rows])[0]
    device=next(head.parameters()).device
    scores=p+head(h.to(device),f.to(device)).cpu()
    a=old.argmax(1)
    b=scores.argmax(1)
    mask=gestures(f)
    ix=torch.arange(len(a))
    drags=mask[ix,a]&mask[ix,b]&(a!=b)
    return dict(frames=len(a),changes=int((a!=b).sum()),drags=int(drags.sum()))

def fork_data(groups,scores):
    # Require local agreement on both alternatives, not just a similar background.
    # A tuple associates a decision in a worse rollout with a preferred candidate.
    pairs=[]
    if not all(groups) or max(scores)-min(scores)<1:return pairs
    spread=max(scores)-min(scores)
    offset=0
    for i,loser in enumerate(groups):
        for j,winner in enumerate(groups):
            gap=scores[j]-scores[i]
            if gap<max(1.,spread*.25):continue
            for t,(a,b) in enumerate(zip(loser,winner)):
                ha,fa,pa,_,ia=a
                hb,fb,pb,_,ib=b
                if F.cosine_similarity(ha,hb).item()<.98:break
                u,v=fa[0,int(ia)],fb[0,int(ib)]
                scale=u.new_tensor([960,540])
                def dist(x,y):
                    return ((x[..., -4:]-y[-4:]).reshape(-1,2,2)*scale).norm(dim=-1).amax(-1)
                if dist(u,v).item()<50:continue
                if not gestures(u) or not gestures(v):break
                def locate(f,p,y):
                    d=dist(f[0],y)
                    sim=F.cosine_similarity(f[0,:,:96],y[None,:96])
                    mask=(d<=45)&(sim>=.90)&gestures(f[0])&(p[0]>-100)
                    if not mask.any():return None
                    return int(d.masked_fill(~mask,1e4).argmin())
                pos=locate(fa,pa,v)
                neg=locate(fb,pb,u)
                if pos is not None and neg is not None and pos!=int(ia) and neg!=int(ib):
                    pairs.append((offset+t,pos,int(ia),float(gap/spread)))
                break
        offset+=len(loser)
    return pairs

def build_preference(pairs,device):
    loc,pos,neg,weight=zip(*pairs)
    i,j,k=[torch.tensor(t,device=device) for t in (loc,pos,neg)]
    w=torch.tensor(weight,device=device)
    w=w/w.sum()
    def margin(logp):
        return logp[i,j]-logp[i,k]
    return margin,w

def verify_needed(result,changes):
    return bool(result.get('entry') and result['entry']['room']=='CombatRoom'
        and result['trigger'] in ('death','hp_drop') and changes['drags']>0)

def verdict(before,after):
    if before['entry']!=after['entry'] or before['hp_in']!=after['hp_in'] or before['floor']!=after['floor']:
        return 'incomparable'
    if before['returned']!=after['returned']:return 'better' if after['returned'] else 'worse'
    if not after['returned']:return 'both_failed'
    if after['loss']!=before['loss']:return 'better' if after['loss']<before['loss'] else 'worse'
    return 'equal'
