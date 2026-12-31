"""Compare sampled decisions at a shared prefix. Uses only observed actions for PPO ratios."""
import itertools
import torch
import torch.nn.functional as F
from sts2_visual_margin import first_choice

def allocate(groups,rewards,weights,adv,fraction):
    if not 0<fraction<=1:raise ValueError('Invalid credit fraction')
    offsets=list(itertools.accumulate([0]+[len(g) for g in groups]))
    if len(weights)!=offsets[-1] or not bool((weights>0).all()):raise ValueError('Missing decisions')
    delta=torch.zeros_like(adv)
    count=0
    for i,j in itertools.combinations(range(len(groups)),2):
        diff=rewards[i]-rewards[j]
        if abs(diff)<1:continue
        one=first_choice(groups[i],groups[j])
        if not one:continue
        t=one[0]
        if any(F.cosine_similarity(x[0],y[0]).item()<.98 for x,y in zip(groups[i][:t+1],groups[j][:t+1])):continue
        # Each side is credited on its own sampled state, never on a guessed counterfactual.
        delta[offsets[i]+t]+=diff
        delta[offsets[j]+t]-=diff
        count+=1
    scale=delta.abs().sum()
    if not count or not scale:return adv,0
    focused=delta/scale*(adv.abs()*weights).sum()/weights
    return (1-fraction)*adv+fraction*focused,count

def trial(d,holdout,steps,fraction,val):
    from sts2_online_policy import Delta,update,distribution
    from sts2_online_rank import unpack,comparison
    head=Delta()
    head.load_state_dict(d['head'])
    groups=unpack(d['branches'])
    idx=[i for i in range(len(groups)) if i!=holdout]
    scores=[d['scores'][i] for i in idx]
    with torch.no_grad():
        if holdout is None:old_val=(val[2]+head(*val[:2])).argmax(1)
    info=update(head,[groups[i] for i in idx],scores,d['bank'],steps=steps,fork_fraction=fraction)
    with torch.no_grad():
        if holdout is not None:
            h,f,p,old,a=d['branches'][holdout]
            lp=distribution(head,h,f,p)
            shift=(lp-old).gather(1,a[:,None]).mean().item()
            gap=d['scores'][holdout]-sum(scores)/len(scores)
            return dict(holdout=holdout,oriented=shift*(1 if gap>0 else -1 if gap<0 else 0),
                        used=bool(gap and not info.get('skipped')),kl=float((old.exp()*(old-lp)).sum(-1).mean()))
        changes=comparison(head,unpack(d['greedy'])[0])
        flips=int((old_val!=(val[2]+head(*val[:2])).argmax(1)).sum())
        return dict(greedy=changes,unrelated=flips,pairs=info.get('credit_pairs',0),
                    kl=info.get('kl'),skipped=info.get('skipped'))

@torch.no_grad()
def margins(before,after,greedy):
    """Measure how much of the original gap to the next distinct drag was closed."""
    from sts2_bbm import gestures
    from sts2_visual_margin import distance
    h,f,p,_,_=greedy
    old=p+before(h,f)
    new=p+after(h,f)
    rows=[]
    for i in range(len(h)):
        a=int(old[i].argmax())
        valid=gestures(f[i])&(p[i]>-100)
        if not valid[a]:continue
        other=valid&(distance(f[i],f[i,a])>=65)
        if not other.any():continue
        b=int(old[i].masked_fill(~other,-torch.inf).argmax())
        gap=float(old[i,a]-old[i,b])
        shift=gap-float(new[i,a]-new[i,b])
        rows.append(dict(frame=i+1,original=a,candidate=b,gap=gap,shift=shift,
                         switched=int(new[i].argmax())==b))
    return rows

def audit_margins():
    import statistics
    from sts2_grpo_ablation import groups
    from sts2_online_policy import Delta,update
    from sts2_online_rank import unpack
    from sts2_online_env import OUT,write
    torch.set_num_threads(1)
    report={}
    for steps in [2,8,16]:
        rows=[]
        for k,d in sorted(groups().items()):
            if not any(t['returned'] for t in d['trials']):continue
            a,b=Delta(),Delta()
            for model in (a,b):model.load_state_dict(d['head'])
            update(b,unpack(d['branches']),d['scores'],d['bank'],steps=steps)
            rows.extend(dict(group=k,**r) for r in margins(a,b,d['greedy'][0]))
        helped=[r for r in rows if r['shift']>0]
        def median(values):
            return statistics.median(values) if values else None
        stats=dict(decisions=len(rows),promoted=len(helped),switched=sum(r['switched'] for r in rows),
                   median_promoted_gap=median([r['gap'] for r in helped]),
                   median_gain=median([r['shift'] for r in helped]),
                   median_fraction=median([r['shift']/r['gap'] for r in helped if r['gap']>0]))
        report[steps]=dict(summary=stats,rows=rows)
        print(steps,stats)
    write(OUT/'drag-margins.json',report)

def bench():
    from sts2_grpo_ablation import groups
    from sts2_online_policy import LAB,sha
    from sts2_online_env import OUT,write
    torch.set_num_threads(1)
    cache=torch.load(LAB/'bbm/val.pt',map_location='cpu',weights_only=True)
    assert cache['manifest']==sha(LAB.parent/'act1-val.jsonl')
    val=list(map(torch.cat,zip(*(r for r in cache['data'].values() if r is not None))))
    # Exclude all-death groups whose original apparent signal came only from idle penalties.
    cases={k:d for k,d in groups().items() if any(t['returned'] for t in d['trials'])}
    report={}
    for steps,fraction in itertools.product((2,8,16), (0.,.25,.5,.75)):
        rows=[]
        for k,d in sorted(cases.items()):
            result=trial(d,None,steps,fraction,val)
            held=[trial(d,i,steps,fraction,None) for i in range(4)]
            rows.append(dict(group=k,**result,held=held))
        usable=[h for r in rows for h in r['held'] if h['used']]
        info=dict(groups=len(rows),drags=sum(r['greedy']['drags'] for r in rows),
             unrelated=sum(r['unrelated'] for r in rows),validation=len(rows)*len(val[0]),
             correct=sum(h['oriented']>0 for h in usable),folds=len(usable),
             signed_mean=sum(h['oriented'] for h in usable)/len(usable),max_kl=max(h['kl'] for h in usable))
        key=f'{steps}-{fraction:g}'
        report[key]=dict(summary=info,rows=rows)
        print(key,info,flush=True)
    write(OUT/'fork-credit.json',report)

def held_out_drags():
    """Train on three branches. Score a first observed difference on branch four."""
    from sts2_grpo_ablation import groups
    from sts2_online_policy import Delta,update
    from sts2_online_rank import unpack,fork_data
    from sts2_online_env import OUT,write
    torch.set_num_threads(1)
    report={}
    for mode in ['default','longer','focused','preference']:
        rows=[]
        for k,d in sorted(groups().items()):
            if not any(t['returned'] for t in d['trials']):continue
            branches=unpack(d['branches'])
            for i,held in enumerate(branches):
                others=[j for j in range(4) if i!=j]
                data=[branches[j] for j in others]
                scores=[d['scores'][j] for j in others]
                old,new=Delta(),Delta()
                for net in (old,new):net.load_state_dict(d['head'])
                options=dict(default={},longer=dict(steps=8),focused=dict(fork_fraction=.5),
                    preference=dict(pairs=fork_data(data,scores)))
                update(new,data,scores,d['bank'],**options[mode])
                for j in others:
                    diff=d['scores'][i]-d['scores'][j]
                    if abs(diff)<1:continue
                    hit=first_choice(held,branches[j])
                    if not hit:continue
                    t,b=hit
                    if any(F.cosine_similarity(m[0],n[0]).item()<.98 for m,n in zip(held[:t+1],branches[j][:t+1])):continue
                    h,f,p,_,a=held[t]
                    win,lose=(int(a),b) if diff>0 else (b,int(a))
                    with torch.no_grad():
                        def margin(net):
                            z=(p+net(h,f))[0]
                            return float(z[win]-z[lose])
                        before,after=margin(old),margin(new)
                    rows.append(dict(group=k,held=i,other=j,step=t+1,before=before,after=after))
        summary=dict(groups=len({x['group'] for x in rows}),comparisons=len(rows),
                     improved=sum(x['after']>x['before'] for x in rows),
                     recovered=sum(x['before']<0<x['after'] for x in rows),
                     regressed=sum(x['after']<0<x['before'] for x in rows))
        report[mode]=dict(summary=summary,rows=rows)
        print(mode,summary)
    write(OUT/'held-out-drags.json',report)

if __name__=='__main__':
    bench()
    audit_margins()
    held_out_drags()
