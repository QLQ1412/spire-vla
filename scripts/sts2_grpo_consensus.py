"""Local action proposals and read-only, leave-one-branch-out diagnostics."""
from collections import defaultdict
import torch
import torch.nn.functional as F
from sts2_bbm import Episodes,gestures
from sts2_online_env import OUT,write
from sts2_online_policy import Delta,update,LAB,sha
from sts2_online_rank import unpack
from sts2_visual_margin import first_choice

@torch.no_grad()
def alternatives(h,f,p,before,after,memory):
    current=p+after
    yield 'grpo',current
    votes=memory.query(h,f,p)
    a=int(current.argmax())
    valid=gestures(f)[0] & (p[0]>-100)
    # Require a credible fork between the current best and a competing drag.
    gain=(after-before)[0]
    allowed=valid & valid[a] & (votes[0]>.03) & (votes[0,a]<-.03)
    for name,scale in [('vote',1),('vote4',4),('vote8',8)]:
        yield name,current+scale*votes if valid[a] else current
    for name,threshold in [('agree',0.),('strong',.03)]:
        score=current.clone()
        ok=allowed & (gain-gain[a]>threshold) & (current[0,a]-current[0]<=2.4)
        if ok.any():
            k=int((votes[0]+gain).masked_fill(~ok,-torch.inf).argmax())
            score[0,k]=current[0,a]+.15
        yield name,score

@torch.no_grad()
def propose(trace,combat,head):
    """Only offer a candidate to the existing map-to-map verification pipeline."""
    from sts2_risk_probe import visual_pair,state_key
    from sts2_visual_margin import MemoryRank,distance
    branches=unpack(combat['branches'])
    old=Delta()
    old.load_state_dict(combat['head'])
    mem=Episodes()
    if not mem.learn(branches,combat['scores']):return None
    device=next(head.parameters()).device
    for i,((h,f,p,_,idx),env,post,_) in enumerate(trace.records):
        key=state_key(env)
        if not key or not trace.progress(env,post):continue
        before=old(h,f)
        after=head(h.to(device),f.to(device)).cpu()
        z=p+after
        a=int(idx)
        if int(z.argmax())!=a:continue
        b=int(dict(alternatives(h,f,p,before,after,mem))['strong'].argmax())
        if a==b or distance(f[0,a],f[0,b])<65:continue
        gap=float(z[0,a]-z[0,b])
        delta=after-before
        shift=float(delta[0,b]-delta[0,a])
        patch=visual_pair(h,f,a,b,gap)
        check=MemoryRank().merged(patch,probe=True)
        for (x,y,w,_,_),*_ in trace.records[:i+1]:
            check(x,y,w,head(x.to(device),y.to(device)).cpu())
        if not check.switches or (check.switches[0]['step'],check.switches[0]['new'])!=(i+1,b):continue
        from sts2_turn_watch import parse
        info=dict(source='risk_probe',matcher='consensus',frame=i+1,gap=gap,grpo_shift=shift,
                  loss=trace.turn_loss([dict(step=i+1)]),turn=parse(env)['turn'],state=key,choice=b)
        trace.evidence.append(info)
        return patch,info
    return None

def train_subset(d,branches,use):
    original,trained=Delta(),Delta()
    for head in (original,trained):head.load_state_dict(d['head'])
    samples=[branches[i] for i in use]
    scores=[d['scores'][i] for i in use]
    update(trained,samples,scores,d.get('bank'))
    memory=Episodes()
    memory.learn(samples,scores)
    return original,trained,memory

def benchmark(data):
    torch.set_num_threads(1)
    cache=torch.load(LAB/'bbm/val.pt',map_location='cpu',weights_only=True)
    assert cache['manifest']==sha(LAB.parent/'act1-val.jsonl')
    val=[row[:3] for row in cache['data'].values() if row is not None]
    pairs=defaultdict(list)
    greedy=defaultdict(list)
    drift=defaultdict(int)
    n=0
    for group,d in sorted(data.items()):
        if not any(t['returned'] for t in d['trials']):continue
        n+=1
        branches=unpack(d['branches'])
        for i,held in enumerate(branches):
            use=[j for j in range(4) if j!=i]
            original,trained,mem=train_subset(d,branches,use)
            for j in use:
                spread=d['scores'][i]-d['scores'][j]
                if abs(spread)<1:continue
                hit=first_choice(held,branches[j])
                if not hit:continue
                t,b=hit
                if any(F.cosine_similarity(x[0],y[0]).item()<.98 for x,y in zip(held[:t+1],branches[j][:t+1])):continue
                h,f,p,_,a=held[t]
                win,lose=(int(a),b) if spread>0 else (b,int(a))
                with torch.no_grad():
                    before,after=original(h,f),trained(h,f)
                    base=(p+before)[0]
                    for name,z in alternatives(h,f,p,before,after,mem):
                        prev=float(base[win]-base[lose])
                        final=float(z[0,win]-z[0,lose])
                        pairs[name].append(dict(group=group,held=i,other=j,step=t+1,before=prev,
                            after=final,old_choice=int(base.argmax()),choice=int(z.argmax()),win=win,lose=lose))
        original,trained,mem=train_subset(d,branches,range(4))
        with torch.no_grad():
            for split,rows in [('greedy',unpack(d['greedy'])[0]),('val',val)]:
                for step,(h,f,p,*_) in enumerate(rows,1):
                    before,after=original(h,f),trained(h,f)
                    a=int((p+before).argmax())
                    for name,z in alternatives(h,f,p,before,after,mem):
                        b=int(z.argmax())
                        if a==b:continue
                        if split=='val':drift[name]+=1
                        elif gestures(f)[0,a] and gestures(f)[0,b]:
                            greedy[name].append(dict(group=group,step=step,old=a,new=b))
    results={}
    for name in ('grpo','vote','vote4','vote8','agree','strong'):
        rows=pairs[name]
        info=dict(pairs=len(rows),groups=len({x['group'] for x in rows}),
                  recovered=sum(x['before']<0<x['after'] for x in rows),
                  regressed=sum(x['after']<0<x['before'] for x in rows),
                  top_gain=sum(x['choice']==x['win'] and x['old_choice']!=x['win'] for x in rows),
                  top_loss=sum(x['choice']!=x['win'] and x['old_choice']==x['win'] for x in rows),
                  greedy=len(greedy[name]),val_changes=drift[name],val_frames=n*len(val))
        results[name]=dict(summary=info,matched=rows,changes=greedy[name])
        print(name,info)
    return results

def prospective(data):
    """One bounded report per new group. Freeze the development cohort at 38."""
    folder=OUT/'consensus-followup'
    folder.mkdir(exist_ok=True)
    import json
    for group,d in sorted(data.items()):
        if group<=38:continue
        path=folder/f'{group%24:02}.json'
        if path.exists() and json.loads(path.read_bytes())['group']>=group:continue
        returned=sum(bool(t['returned']) for t in d['trials'])
        results=benchmark({group:d}) if returned else {}
        write(path,dict(group=group,returned=returned,results=results,
                        reason='no survivor' if not returned else
                        'no comparable pair' if not results['agree']['matched'] else None))

@torch.no_grad()
def cross_battle(data):
    """Look for visual support from earlier combats only. Target returns are hidden."""
    memory=Episodes()
    stats=[]
    for group,d in sorted(data.items()):
        if not any(t['returned'] for t in d['trials']):continue
        model=Delta()
        model.load_state_dict(d['head'])
        greedy=unpack(d['greedy'])[0]
        counts=dict(group=group,prior_pairs=len(memory),drags=0,both_matched=0,changed=0)
        for h,f,p,_,_ in greedy:
            z=p+model(h,f)
            a=int(z.argmax())
            if not gestures(f)[0,a] or (gestures(f)[0] & (p[0]>-100)).sum()<2:continue
            counts['drags']+=1
            vote=memory.query(h,f,p)
            if vote[0,a]<-.03 and vote.max()>.03:
                counts['both_matched']+=1
                counts['changed']+=int(int((z+vote).argmax())!=a)
        if len(memory):stats.append(counts)
        memory.learn(unpack(d['branches']),d['scores'])
    summary={key:sum(d[key] for d in stats) for key in ('drags','both_matched','changed')}
    return dict(groups=len(stats),**summary,rows=stats)

if __name__=='__main__':
    from sts2_grpo_ablation import groups
    data=groups()
    write(OUT/'grpo-consensus.json',benchmark(data))
    write(OUT/'grpo-transfer.json',cross_battle(data))
