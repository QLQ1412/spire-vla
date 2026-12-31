"""Training-only action credit for repeated combat observations across rollouts.

Compare decisions at different step numbers, including reconvergence after a
different prefix. A signature is an observable match, not proof of identical RNG.
No signature or outcome is an input to the screenshot actor.
"""
from collections import defaultdict
from itertools import combinations
import torch
from sts2_bbm import gestures
from sts2_visual_margin import first_choice,distance
from sts2_risk_probe import state_key,visual_pair
from sts2_turn_watch import parse


def followup(records,i,start):
    """Observed suffix, not a causal reward. Stop at the first missing transition."""
    last=start
    for _,pre,post,_ in records[i+1:]:
        if parse(pre)!=last:break
        after=parse(post)
        if post['dead'] or (after and after['turn']==start['turn']+1):
            return dict(later_damage=sum(start['enemies'].values())-sum(last['enemies'].values()),
                        later_block=last['shield']-start['shield'],left=last['energy'],
                        survived=not post['dead'],response_hp=post['hp'])
        if (not after or after['turn']!=start['turn'] or
                not after['enemies'].keys()<=last['enemies'].keys()):break
        last=after
    return {}


def reversible(tags):
    """Identify A -> B -> A hand visibility oscillations, including repeated ones."""
    def idle(t):
        return (t and t.get('block')==t.get('damage')==0 and t.get('spent',0)==0
                and t.get('hp_delta',0)==0 and t.get('after') and t['after']!=t['key'])
    skip=set()
    for i,(a,b) in enumerate(zip(tags,tags[1:])):
        if (idle(a) and idle(b) and a['key']==b['after'] and a['after']==b['key']
                and a.get('turn')==b.get('turn')):
            skip.update((i,i+1))
    return skip


def clean_tags(tags):
    if not tags:return tags
    skip=reversible(tags)
    return [None if i in skip else t for i,t in enumerate(tags)]


def labels(trace):
    rows=[]
    for step,(row,env,post,_) in enumerate(trace.records,1):
        a=parse(env)
        if not a or not gestures(row[1])[0,int(row[4])] or not trace.progress(env,post):
            rows.append(None)
            continue
        b=parse(post)
        tag=dict(key=state_key(env),turn=a['turn'],after=state_key(post),
            next_turn=trace.next_turn_key(step),turn_loss=trace.turn_loss([dict(step=step)]),
            damage=None,block=None,energy=a['energy'],hp=a['hp'])
        if b and b['turn']==a['turn'] and b['enemies'].keys()<=a['enemies'].keys():
            tag.update(damage=sum(a['enemies'].values())-sum(b['enemies'].values()),
                       block=b['shield']-a['shield'],spent=a['energy']-b['energy'],
                       hand_delta=len(b['cards'])-len(a['cards']),hp_delta=b['hp']-a['hp'],
                       **followup(trace.records,step-1,b))
        rows.append(tag)
    return clean_tags(rows)


def align(anchor,other):
    """Project an executed drag onto a candidate in the anchor image."""
    _,f,p,_,_=anchor
    v=other[1][0,int(other[4])]
    d=distance(f[0],v)
    sim=torch.nn.functional.cosine_similarity(f[0,:,:96],v[None,:96])
    mask=(d<45)&(sim>.94)&gestures(f[0])&(p[0]>-100)
    if mask.any():return int(d.masked_fill(~mask,1e4).argmin())


def comparisons(branches,meta,trials):
    """One vote per branch and state. Discard overlapping outcome ranges."""
    if not meta or len(meta)!=len(branches) or not trials:return []
    grouped=defaultdict(list)
    offset=0
    for branch,(rows,tags,end) in enumerate(zip(branches,meta,trials,strict=True)):
        if (tags and len(tags)==len(rows) and end['reason'] in ('death','act1_complete','map_return')
            and all(end.get(k)==trials[0].get(k) for k in ('entry','floor','hp_in'))):
            seen=set()
            for i,tag in enumerate(clean_tags(tags)):
                if not tag or tag['key'] in seen:continue
                seen.add(tag['key'])
                grouped[tag['key']].append((rows[i],tag,branch,offset+i))
        offset+=len(rows)
    result=[]
    for key,obs in grouped.items():
        if len(obs)<2:continue
        # Use the frame where the most executed actions can be cross-matched.
        choice=max(obs,key=lambda a:sum(align(a[0],o[0]) is not None for o in obs))
        by=defaultdict(list)
        for o in obs:
            k=align(choice[0],o[0])
            if k is not None:by[k].append(o)
        def value(o):
            r=trials[o[2]]
            return r['hp_out'] if r['returned'] else -100
        for a,b in combinations(by.values(),2):
            if min(map(value,a))<min(map(value,b)):a,b=b,a
            gap=min(map(value,a))-max(map(value,b))
            if gap<3:continue
            # Both endpoints need support, even if one branch was much longer.
            win=min(a,key=value)
            lose=max(b,key=value)
            if any(x[1][k] and x[1][k]==y[1][k] for x in a for y in b for k in ('after','next_turn')):continue
            hit=first_choice([lose[0]],[win[0]])
            if not hit:continue
            loc=lose[3]
            pos,neg=hit[1],int(lose[0][4])
            if distance(lose[0][1][0,pos],lose[0][1][0,neg])<65:continue
            result.append(dict(key=key,loc=loc,pos=pos,neg=neg,gap=gap,support=[len(a),len(b)],
                               win=win[2],lose=lose[2],turn=win[1]['turn']))
    return result


def preferences(matches):
    # Equalize total credit per state, independent of its number of alternatives.
    total=defaultdict(float)
    for m in matches:total[m['key']]+=min(24,m['gap'])
    return [(m['loc'],m['pos'],m['neg'],min(24,m['gap'])/total[m['key']]) for m in matches]


@torch.no_grad()
def propose(trace,combat,head):
    """Nominate one real drag for a controlled rerun, never apply to live play."""
    from sts2_online_rank import unpack
    if not combat.get('matched'):return None
    rows=[row for branch in unpack(combat['branches']) for row in branch]
    candidates=[]
    for i,(row,env,post,_) in enumerate(trace.records):
        key=state_key(env)
        if not key or not trace.progress(env,post):continue
        for m in combat['matched']:
            if m['key']!=key:continue
            sample=rows[m['loc']]
            a=align(row,sample)
            if a!=int(row[4]):continue
            b=align(row,(*sample[:4],torch.tensor([m['pos']])))
            h,f,p,_,_=row
            if b is None or a==b or distance(f[0,a],f[0,b])<65:continue
            device=next(head.parameters()).device
            z=p+head(h.to(device),f.to(device)).cpu()
            gap=float(z[0,a]-z[0,b])
            if int(z.argmax())!=a or gap>2.4:continue
            info=dict(source='risk_probe',matcher='state_credit',frame=i+1,state=key,
                      turn=m['turn'],gap=gap,choice=b,support=m['support'],outcome_gap=m['gap'],
                      loss=trace.turn_loss([dict(step=i+1)]))
            trace.evidence.append(info)
            score=min(24,m['gap'])+sum(m['support'])-2*gap
            candidates.append((score,visual_pair(h,f,a,b,gap),info))
    if candidates:return max(candidates,key=lambda c:c[0])[1:]
