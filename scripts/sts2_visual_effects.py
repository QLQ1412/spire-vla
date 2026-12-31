"""Compare low-cost, action-conditioned predictions on chronological self-play.

Training labels come from real mouse transitions only. The features are the
frozen visual source/target tokens already computed by the online policy.
"""
from collections import Counter,defaultdict
from itertools import combinations
import time
import torch
from torch.nn import functional as F
from sts2_bbm import directed,gestures
from sts2_online_env import OUT,write
from sts2_online_rank import unpack
from sts2_turn_fit import auc


def examples(data):
    from sts2_state_credit import clean_tags
    out=[]
    for g,d in sorted(data.items()):
        if not d.get('labels') or not d.get('seed'):continue
        seen=set()
        for rows,tags in zip(unpack(d['branches']),d['labels'],strict=True):
            if not tags or len(rows)!=len(tags):continue
            for (h,f,p,_,idx),t in zip(rows,clean_tags(tags)):
                if not t or t['damage'] is None or t['block'] is None:continue
                if not 0<=t['damage']<=100 or not 0<=t['block']<=60:continue
                a=int(idx)
                if p[0,a]<=-100 or not gestures(f)[0,a]:continue
                # Do not multiply the same transition by its replay count.
                key=(t['key'],t['after'])
                if key in seen:continue
                seen.add(key)
                out.append(dict(group=g,seed=d['seed'],key=t['key'],after=t['after'],h=h,f=f,p=p,idx=a,
                    spent=t.get('spent'),hand_delta=t.get('hand_delta'),
                    label=[t['damage'],t['block']]))
    return out


def batch(rows):
    h,f,p=(torch.cat([r[k] for r in rows]) for k in ('h','f','p'))
    ix=torch.tensor([r['idx'] for r in rows])
    label=torch.tensor([r['label'] for r in rows],dtype=torch.float)
    return (h,f,p),ix,label


def features(h,f,p):
    source=F.normalize(f[:,:,:48],dim=-1)
    target=F.normalize(f[:,:,48:96],dim=-1)
    scene=F.normalize(h,dim=-1)[:,None].expand(-1,f.size(1),-1)
    mask=gestures(f)&(p>-100)
    mean=(source*mask[...,None]).sum(1,keepdim=True)/mask.sum(1,keepdim=True).clamp_min(1)[...,None]
    return dict(source=source,target=target,relative=F.normalize(source-mean,dim=-1),
                scene=scene,xy=f[:,:,-4:])


def kernel(mode,left,right):
    def sim(k):
        return left[k]@right[k].T
    def radial(k):
        return torch.exp(4*(sim(k)-1))
    if mode=='geometry':
        return torch.exp(-3*torch.cdist(left['xy'],right['xy']).square())
    if mode=='scene':return radial('scene')
    if mode=='source':return radial('source')
    if mode=='joint':
        return torch.exp(4*(.5*(sim('source')+sim('target'))-1))
    if mode not in ('factor','set'):raise ValueError(mode)
    # A source-specific effect can transfer across targets. Context acts
    # as a residual term, without suppressing the source match entirely.
    base=radial('source')
    out=base+.25*radial('target')+.5*base*radial('scene')
    if mode=='set':out=out+.35*radial('relative')
    return out


class Effect:
    def __init__(self,rows,mode):
        self.mode=mode
        x,a,y=batch(rows)
        self.train={k:v[torch.arange(len(a)),a] for k,v in features(*x).items()}
        targets=torch.cat([y.clamp_max(24),(y>0).float()],dim=1)
        k=kernel(mode,self.train,self.train)
        self.weights=torch.linalg.solve(k+.1*torch.eye(len(k)),targets)

    def __call__(self,h,f,p):
        x={k:v.flatten(0,1) for k,v in features(h,f,p).items()}
        z=(kernel(self.mode,x,self.train)@self.weights).reshape(len(h),f.size(1),4)
        return torch.cat([z[:,:,:2].clamp(0,24),z[:,:,2:].clamp(0,1)],dim=2)


def training_rows(data,seed,group,main=None):
    earlier={g:d for g,d in data.items() if g<group and d.get('seed') and d['seed']!=seed}
    pool=examples(earlier)
    if main:
        extra=examples({n:d for n,d in main.items() if d['group']<group and d['seed']!=seed})
        observed={(r['seed'],r['key'],r['after']) for r in pool}
        unique=[]
        for r in extra:
            key=r['seed'],r['key'],r['after']
            if key in observed:continue
            observed.add(key)
            unique.append(r)
        pool.extend(unique[-256:])
    return pool[-768:]


def train_past(data,seed,group,main=None):
    rows=training_rows(data,seed,group,main)
    if len(rows)<100 or len({r['seed'] for r in rows})<2:return None
    return Effect(rows,'source'),Effect(rows,'factor')


def upgrades(models,h,f,p,score,a):
    """Require predicted improvement in one effect with little cost in the other."""
    from sts2_visual_margin import distance
    valid=gestures(f)[0]&(p[0]>-100)
    if int(score.argmax())!=a or not valid[a] or valid.sum()<2:return
    estimates=torch.stack([m(h,f,p)[0,:,:2] for m in models])
    if not estimates.isfinite().all():return
    if float(estimates[:,a].amax(1).min())<3:return
    for b in valid.nonzero().flatten().tolist():
        if a==b or distance(f[0,a],f[0,b])<65:continue
        gap=float(score[0,a]-score[0,b])
        if gap>2.4:continue
        delta=(estimates[:,b]-estimates[:,a]).amin(0)
        if delta.min()<-.75 or delta.max()<3:continue
        yield b,dict(damage=float(delta[0]),block=float(delta[1]),gap=gap,
                     control=estimates[:,a].tolist(),candidate=estimates[:,b].tolist())


@torch.no_grad()
def propose(trace,head,seed,group,*,main_tags=None):
    from sts2_grpo_ablation import groups
    from sts2_risk_probe import state_key,visual_pair
    from sts2_turn_watch import parse
    from sts2_main_effects import cached
    models=train_past(groups(),seed,group,cached())
    if not models:return None
    from sts2_state_credit import labels
    tags=main_tags if main_tags is not None else labels(trace)
    device=next(head.parameters()).device
    best=None
    for i,((h,f,p,_,idx),env,post,_) in enumerate(trace.records,1):
        state=parse(env)
        if not state or not tags[i-1] or not trace.progress(env,post):continue
        if main_tags is not None:
            tag=main_tags[i-1]
            # Avoid displacing draws, free setup cards, uncertain transitions or
            # turns where the player did not lose any meaningful amount of HP.
            if (not tag or tag.get('spent',0)<=0 or tag['hand_delta']>=0
                    or not tag.get('survived') or (tag.get('turn_loss') or 0)<3
                    or max(tag['damage'],tag['block'])<3):continue
        a=int(idx)
        z=p+head(h.to(device),f.to(device)).cpu()
        for b,details in upgrades(models,h,f,p,z,a):
            loss=trace.turn_loss([dict(step=i)])
            if loss is None:continue
            # A block-only upgrade has no demonstrated use if there was no damage.
            benefit=details['damage']*.55+min(loss,details['block'])-.5*details['gap']
            if benefit<1:continue
            if main_tags is not None:
                # The current action has already been executed. Reject an
                # apparent gain explained by underestimating its real effect.
                baseline=torch.tensor([tag['damage'],tag['block']])
                diff=(torch.tensor(details['candidate'])-baseline).amin(0)
                if diff.min()<-.75 or diff.max()<3:continue
            info=dict(source='risk_probe',matcher='visual_effect',state=state_key(env),
                frame=i,choice=b,turn=state['turn'],loss=loss,merit=benefit,**details)
            trace.evidence.append(info)
            if best is None or benefit>best[0]:
                best=benefit,visual_pair(h,f,a,b,details['gap']),info
    return best[1:] if best else None


def evaluate(y,z):
    stats={}
    for i,name in enumerate(('damage','block')):
        stats[name+'_mae']=round(float((z[:,i]-y[:,i]).abs().mean()),4)
        stats[name+'_auc']=auc(z[:,i+2],(y[:,i]>0).float())
    stats['mae']=round(float((z[:,:2]-y).abs().mean()),4)
    return stats


def assess(train,test):
    x,idx,y=batch(test)
    valid=torch.arange(len(idx))
    flag=directed(x[1])[valid,idx].long()
    tr,act,ty=batch(train)
    train_flag=directed(tr[1])[torch.arange(len(act)),act]
    labels=torch.cat([ty,(ty>0).float()],dim=1)
    naive=torch.stack([labels[train_flag==k].mean(0) if (train_flag==k).any() else labels.mean(0)
                       for k in (0,1)])
    report=dict(directed=evaluate(y,naive[flag]))
    for mode in ('geometry','scene','source','joint','factor','set'):
        model=Effect(train,mode)
        z=model(*x)[valid,idx]
        report[mode]=evaluate(y,z)
    return report


def matched_effects(train,test):
    """Predict differences before reading the held-out outcomes of both actions."""
    from sts2_visual_margin import first_choice
    x,idx,y=batch(test)
    context=defaultdict(list)
    for i,row in enumerate(test):context[(row['group'],row['key'])].append(i)
    def at(i):return (*(v[i:i+1] for v in x),None,idx[i:i+1])
    preds=torch.stack([Effect(train,m)(*x)[:,:,:2] for m in ('source','factor')])
    result=Counter()
    for ids in context.values():
        for i,j in combinations(ids,2):
            where=first_choice([at(i)],[at(j)])
            if not where:continue
            result['observed_pairs']+=1
            diff=preds[:,i,where[1]]-preds[:,i,int(idx[i])]
            for sign in (1,-1):
                change=(sign*diff).amin(0)
                if change.min()<-.75 or change.max()<3:continue
                result['predicted_improvement']+=1
                observed=sign*(y[j]-y[i])
                result['confirmed_immediate']+=int(observed.min()>=0 and observed.max()>=3)
                result['tradeoff']+=int(observed.min()<0)
    return dict(result)


def benchmark(data):
    rows=examples(data)
    seeds=list(dict.fromkeys(r['seed'] for r in rows))
    if len(seeds)<3:return dict(skipped='need three independent seeds')
    folds=[]
    for i,seed in enumerate(seeds[1:],1):
        train=[r for r in rows if r['seed'] in seeds[:i]][-768:]
        test=[r for r in rows if r['seed']==seed]
        metrics=assess(train,test)
        folds.append(dict(seed=seed,train=len(train),test=len(test),metrics=metrics,
                          observed=matched_effects(train,test)))
    # Freeze the selection on earlier seed(s) before checking the final one.
    cost={m:sum(row['metrics'][m]['mae'] for row in folds[:-1])/(len(folds)-1)
          for m in folds[0]['metrics']}
    chosen=min(cost,key=cost.get)
    return dict(n=len(rows),counts=dict(Counter(r['seed'] for r in rows)),folds=folds,
                selected=chosen,prior_cost=cost,last=folds[-1]['metrics'][chosen])


@torch.no_grad()
def coverage(models,model,split,cost=None):
    """Inspect the proposed switches on unseen frames. Score annotations last."""
    from sts2_online_policy import LAB,sha
    from sts2_lab_semantic import values
    cache=torch.load(LAB/'bbm'/(split+'.pt'),map_location='cpu',weights_only=True)
    if cache['manifest']!=sha(LAB.parent/f'act1-{split}.jsonl'):raise ValueError('Stale frames')
    ids=[k for k,row in cache['data'].items() if row is not None]
    h,f,p,_=map(torch.cat,zip(*(cache['data'][k] for k in ids)))
    z=p+model(h,f)
    original=z.argmax(1)
    next_action=original.clone()
    for i,a in enumerate(original.tolist()):
        changes=list(upgrades(models,h[i:i+1],f[i:i+1],p[i:i+1],z[i:i+1],a))
        if not changes:continue
        def priority(row):
            info=row[1]
            return info['damage']*.55+info['block']-.5*info['gap']
        next_action[i]=max(changes,key=priority)[0]
    changed=original!=next_action
    if cost is not None:
        from sts2_card_cost import affordable
        probs=cost(f)
        allowed=torch.zeros_like(changed)
        for i in changed.nonzero().flatten().tolist():
            a,b=int(original[i]),int(next_action[i])
            allowed[i]=affordable(probs[i],a,b,int(probs[i,a].argmax()))
    annot=torch.load(LAB/(split+'-semantic.pt'),map_location='cpu',weights_only=True)
    if annot['manifest']!=cache['manifest']:raise ValueError('Stale labels')
    labels=annot['targets'][ids]
    index=torch.arange(len(h))
    scored=values((f[:,:,-4:]+1)/2,labels)
    valid=labels[:,0,0]>0
    before=scored[index,original]
    after=scored[index,next_action]
    def total(k):return int((changed&valid&k).sum())
    out=dict(frames=len(ids),eligible=int(valid.sum()),changes=int(changed.sum()),
                checked=total(valid),unmatched=total(after[:,0]==0),
                gained=total(after[:,2]>before[:,2]),lost=total(after[:,2]<before[:,2]))
    if cost is not None:
        out['cost_filter']=dict(checked=total(allowed),gained=total(allowed&(after[:,2]>before[:,2])),
                                lost=total(allowed&(after[:,2]<before[:,2])))
    return out


if __name__=='__main__':
    from sts2_grpo_ablation import groups
    torch.set_num_threads(1)
    start=time.monotonic()
    data=groups()
    out=benchmark(data)
    from sts2_online_policy import LAB,Delta
    models=train_past(data,None,max(data,default=0)+1)
    if models and (OUT/'state.pt').exists():
        from sts2_card_cost import load_cost
        cost=load_cost()
        model=Delta()
        model.load_state_dict(torch.load(OUT/'state.pt',map_location='cpu',weights_only=True)['head'])
        out['coverage']={name:coverage(models,model,name,cost) for name in ('val','test')
                         if (LAB/(name+'-semantic.pt')).exists() and (LAB/'bbm'/(name+'.pt')).exists()}
    print(out)
    write(OUT/'visual-coverage.json',dict(seconds=time.monotonic()-start,**out))
