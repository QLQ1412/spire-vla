"""Fit a small visual ranking policy from one successful exploration.

No clocks, frame indices, map state or replayed mouse paths at inference.
Only rerank existing playable-looking drag proposals. Test in isolation.
"""
import torch
from torch.nn import functional as F
from sts2_bbm import gestures
from sts2_online_env import OUT,write
from sts2_online_policy import Delta


def encode(h,f,p):
    valid=gestures(f)&(p>-100)
    source=F.normalize(f[:,:,:48],dim=-1)
    target=F.normalize(f[:,:,48:96],dim=-1)
    xy=f[:,:,-4:]
    # Match the set of visible alternatives, invariant to proposal order.
    pool=F.normalize((source*valid.unsqueeze(-1)).sum(1),dim=-1)
    return F.normalize(h,dim=-1),pool,source,target,xy,valid


def similarity(x,y):
    h,pool,src,dst,xy,mask=x
    hh,pp,ss,dd,yy=y
    scene=h@hh.T
    hand=pool@pp.T
    card=src.flatten(0,1)@ss.T
    target=dst.flatten(0,1)@dd.T
    gap=(xy.flatten(0,1)[:,None]-yy).reshape(len(h)*src.size(1),len(ss),2,2)
    dist=(gap*gap.new_tensor([960,540])).norm(dim=-1).amax(-1)
    local=(12*(card-1)+4*(target-1)-(dist/48).square()).view(*mask.shape,-1)
    joint=local+(6*(scene-1)+4*(hand-1))[:,None]
    return joint.clamp_max(0).exp()


class Winner:
    """Regularized kernel fit on all valid drags, including unchanged decisions."""
    def __init__(self,branch,head):
        h,f,p,_,a=branch
        x=encode(h,f,p)
        valid=x[-1]
        i=torch.arange(len(a))
        z=p+head(h,f).detach()
        train=valid[i,a]&valid[i,z.argmax(1)]&(valid.sum(1)>=2)
        if not train.any():raise ValueError('No competing drags')
        support=train[:,None]&valid
        rows,j=support.nonzero(as_tuple=True)
        self.keys=tuple(t[rows] if t.ndim==2 else t[rows,j] for t in x[:-1])
        k=similarity(x,self.keys)[rows,j]
        # Learn to distinguish the chosen card from plausible alternatives,
        # even if their positions swap between frames.
        y=(a[rows]==j).float()
        self.weights=torch.linalg.solve(k+.04*torch.eye(len(rows)),y)
        self.cache=None

    def export(self):
        return dict(keys=self.keys,weights=self.weights)

    @classmethod
    def restore(cls,store):
        if not store:return None
        model=cls.__new__(cls)
        model.keys=store['keys']
        model.weights=store['weights']
        model.cache=None
        return model

    def scores(self,h,f,p,z,*,threshold=.5):
        if self.cache is None or self.cache[1].device!=h.device:
            self.cache=tuple(t.to(h.device) for t in self.keys),self.weights.to(h.device)
        keys,weights=self.cache
        x=encode(h,f,p)
        sim=similarity(x,keys)
        conf=sim.amax(-1)
        pred=sim@weights
        valid=x[-1]
        top=z.argmax(1,keepdim=True)
        support=valid&(conf>=threshold)
        b=pred.masked_fill(~support,-1e4).argmax(1,keepdim=True)
        margin=pred.gather(1,b)-pred.gather(1,top)
        gap=z.gather(1,top)-z.gather(1,b)
        use=(support.gather(1,top)&support.gather(1,b)&(margin>.35)
             &(pred.gather(1,b)>.45)&(gap<=3.2))
        return z.scatter_add(1,b,torch.where(use,gap+.15,0.))


def winner_index(d):
    valid=[i for i,t in enumerate(d['trials']) if t['returned'] and
           all(t[k]==d['result'][k] for k in ('floor','entry','hp_in'))]
    if valid:return max(valid,key=d['scores'].__getitem__)


@torch.no_grad()
def schedule(d,head):
    """Only spend extra restores on a fatal combat with a multi-drag rescue."""
    from sts2_state_credit import clean_tags
    if (d['result']['reason']!='death' or not d.get('prefix') or not d.get('labels')
            or (d['result'].get('entry') or {}).get('room')!='CombatRoom'):return
    idx=winner_index(d)
    if idx is None or not d['labels'][idx]:return
    tags=clean_tags(d['labels'][idx])
    branch=d['branches'][idx]
    if len(tags)!=len(branch[0]):return
    mask=torch.tensor([bool(t) for t in tags])
    if int(mask.sum())<3:return
    good=[t[mask] for t in branch]
    h,f,p,_,a=good
    device=next(head.parameters()).device
    z=p+head(h.to(device),f.to(device)).cpu()
    if int(((z.argmax(1)!=a)&gestures(f)[torch.arange(len(h)),z.argmax(1)]).sum())<3:return
    # Fit on CPU without consuming the live policy's random sequence.
    with torch.random.fork_rng(devices=[]):
        cpu=Delta()
        cpu.load_state_dict(head.state_dict())
        rank=Winner(good,cpu)
    before=d['greedy'][0]
    if not before:return
    h,f,p=before[:3]
    z=p+cpu(h,f)
    changes=int((rank.scores(h,f,p,z,threshold=.35).argmax(1)!=z.argmax(1)).sum())
    if changes:
        return dict(variant='battle_rank',group=d['group'],seed=d['seed'],result=d['result'],
                    candidate_rank=rank.export(),branch=idx,changes=changes,results=[])


def accepted(results):
    if [r['kind'] for r in results]!=['winner','control','winner']:return False
    ref=results[1]['result']
    if ref['reason']!='death':return False
    return all(r['result']['reason'] in ('map_return','act1_complete') and r['switches']
               and all(r['result'][k]==ref[k] for k in ('entry','hp_in','floor'))
               for r in (results[0],results[2]))


@torch.no_grad()
def verify(game,actor,state,episode,status):
    """One checkpointable round. Both arms use the same policy except for the ranker."""
    from sts2_risk_probe import Trace
    from sts2_state_credit import labels
    task=state['verify']
    d=state['last_combat']
    if (task['group']!=d['group'] or d['seed']!=task['seed'] or state.get('pending')
            or d['before']['rng']['seed']!=task['seed']):raise ValueError('Mismatched battle test')
    results=task['results']
    i=len(results)
    kind=('winner','control','winner')[i]
    def live(e,n):
        status('battle_rank',seed=d['seed'],variant=kind,attempt=i+1,actions=n,
               floor=e['floor'],hp=e['hp'],results=results)
    live(dict(floor=d['result']['floor'],hp=d['result']['hp_in']),0)
    start=game.restore(d['before'])
    rate,fast=game.rate,game.fast_drag
    trace=Trace()
    try:
        game.rate=d['result'].get('pace',1.)
        game.fast_drag=d['result'].get('fast_drag',False)
        actor.winner=Winner.restore(task['candidate_rank']) if kind=='winner' else None
        _,end,rows,_=episode(game,actor,start,live,fixed=d['prefix'],expected=d['result']['entry'],trace=trace)
    finally:
        actor.winner=None
        game.rate,game.fast_drag=rate,fast
    with torch.random.fork_rng(devices=[]):
        cpu=Delta()
        cpu.load_state_dict(actor.head.state_dict())
        switches=changed_steps(rows,cpu)
    results.append(dict(kind=kind,result=end,switches=switches,comparison=diagnose(d,rows,labels(trace))))
    if i==0 and end['returned'] and switches:return
    if i==1 and end['reason']=='death':return
    keep=accepted(results)
    if keep:
        # One bounded slot. Store only visual support vectors and coefficients.
        state['battle_policy']=task['candidate_rank']
        actor.battle=Winner.restore(state['battle_policy'])
    return dict(event='battle_verify',group=d['group'],seed=d['seed'],floor=d['result']['floor'],
                branch=task['branch'],adopted=keep,results=results)


def prepare():
    """Freeze the last finished group for an explicit, isolated next-session test."""
    import os
    saved=torch.load(OUT/'state.pt',weights_only=True,map_location='cpu')
    state=saved['state']
    d=state['last_combat']
    if (not d.get('prefix') or not d.get('labels') or winner_index(d) is None
            or state.get('verify') or (OUT/'winner-request.json').exists()):
        raise ValueError('Need a finished group with a winning branch and no pending trial')
    tmp=OUT/'winner-eval.tmp'
    torch.save(dict(combat=d,head=saved['head'],config=saved['config'],
                    memory=state.get('accepted_visual')),tmp)
    os.replace(tmp,OUT/'winner-eval.pt')
    write(OUT/'winner-request.json',dict(group=d['group']))


def diagnose(d,rows,tags):
    """Count matched states separately from agreement after trajectory drift."""
    from sts2_online_rank import unpack
    from sts2_visual_margin import distance
    from sts2_state_credit import align
    idx=winner_index(d)
    training=unpack([d['branches'][idx]])[0]
    reference={t['key']:(row,t) for row,t in zip(training,d['labels'][idx]) if t}
    matched=agree=missing=0
    divergence=None
    for i,(row,t) in enumerate(zip(rows,tags,strict=True)):
        if not t or t['key'] not in reference:continue
        ref,target=reference[t['key']]
        matched+=1
        same=distance(row[1][0,int(row[4])],ref[1][0,int(ref[4])]).item()<45
        agree+=int(same)
        available=align(row,ref) is not None
        missing+=int(not available)
        if divergence is None and t['after']!=target['after']:
            divergence=dict(step=i+1,turn=t['turn'],gesture_agrees=same,available=available)
    return dict(matched=matched,agree=agree,missing=missing,first_difference=divergence)


@torch.no_grad()
def trial(game,actor,state,episode):
    """Opt-in matched repeats. The live checkpoint, RNG and map never advance."""
    import copy,time
    from sts2_online_env import read
    from sts2_online_policy import LAB,sha
    from sts2_online_rank import pack
    from sts2_visual_margin import MemoryRank
    from sts2_risk_probe import Trace
    from sts2_state_credit import labels
    request=OUT/'winner-request.json'
    if not request.is_file():return
    job=read(request)
    saved=torch.load(OUT/'winner-eval.pt',map_location='cpu',weights_only=True)
    d=saved['combat']
    idx=winner_index(d)
    if (saved['config']!=sha(LAB/'switch.policy.json') or d['group']!=job['group']
            or not d['prefix'] or d['seed']!=d['before']['rng']['seed'] or idx is None
            or d['result']['entry']['room']!='CombatRoom'):raise ValueError('Invalid winner evaluation')
    controls=job.setdefault('results',[])
    original=copy.deepcopy(actor.head.state_dict())
    memory=actor.rank_memory
    rate,fast=game.rate,game.fast_drag
    with torch.random.fork_rng(devices=[0]):
        try:
            actor.head.load_state_dict(saved['head'])
            cpu=Delta()
            cpu.load_state_dict(saved['head'])
            rank=Winner(d['branches'][idx],cpu)
            game.rate=d['result'].get('pace',1.)
            game.fast_drag=True
            for i,kind in enumerate(('winner','control','winner')):
                if i<len(controls):continue
                if i==2 and not controls[0]['result']['returned']:break
                def status(e,n):
                    info={k:state[k] for k in ('run','nodes','updates','groups','completed','deaths','failures')}
                    write(OUT/'live.json',dict(info,phase='winner_trial',variant=kind,attempt=i+1,
                          time=time.time(),session=game.token,pid=game.pid,seed=d['seed'],
                          floor=e['floor'],hp=e['hp'],actions=n,results=controls))
                status(dict(floor=d['result']['floor'],hp=d['result']['hp_in']),0)
                start=game.restore(d['before'])
                actor.rank_memory=MemoryRank(saved['memory'])
                actor.winner=rank if kind=='winner' else None
                trace=Trace()
                _,end,rows,_=episode(game,actor,start,status,fixed=d['prefix'],
                                     expected=d['result']['entry'],trace=trace)
                tagged=labels(trace)
                switches=changed_steps(rows,cpu)
                record=dict(kind=kind,result=end,switches=switches,comparison=diagnose(d,rows,tagged))
                torch.save(dict(branches=pack([rows]),labels=[tagged],seed=d['seed'],group=d['group'],**record),
                           OUT/f'winner-trial-{i}.pt')
                controls.append(record)
                write(request,job)
                print('winner trial',record,flush=True)
        finally:
            actor.winner=None
            actor.rank_memory=memory
            actor.head.load_state_dict(original)
            actor.reset()
            game.rate,game.fast_drag=rate,fast
    request.replace(OUT/'winner-done.json')


@torch.no_grad()
def changed_steps(rows,head):
    return [n+1 for n,(h,f,p,_,a) in enumerate(rows) if int((p+head(h,f)).argmax())!=int(a)]


@torch.no_grad()
def benchmark(data):
    from sts2_state_credit import align
    from sts2_online_rank import unpack
    from sts2_visual_margin import distance
    reports=[]
    for g,d in sorted(data.items()):
        if not d.get('labels') or not d.get('result'):continue
        idx=winner_index(d)
        if idx is None or not d['labels'][idx]:continue
        head=Delta()
        head.load_state_dict(d['head'])
        try:net=Winner(d['branches'][idx],head)
        except ValueError:continue
        train=unpack([d['branches'][idx]])[0]
        refs={t['key']:r for r,t in zip(train,d['labels'][idx]) if t}
        for threshold in (.35,.5,.7):
            result=dict(group=g,threshold=threshold,fit=0,need=0,matched=0,gain=0,loss=0,
                        greedy=0,other=0,drift=0)
            for i,rows in enumerate(d['branches']):
                h,f,p,_,a=rows
                z=p+head(h,f)
                before=z.argmax(1)
                after=net.scores(h,f,p,z,threshold=threshold).argmax(1)
                if i==idx:
                    wrong=(a!=before)&gestures(f)[torch.arange(len(a)),a]
                    result['need']=int(wrong.sum())
                    result['fit']=int(((a==after)&wrong).sum())
                    continue
                for n,(row,tag) in enumerate(zip(unpack([rows])[0],d['labels'][i] or [])):
                    if not tag or tag['key'] not in refs:continue
                    ref=refs[tag['key']]
                    k=align(row,ref)
                    if k is None:continue
                    result['matched']+=1
                    correct=distance(f[n],f[n,k])<45
                    result['gain']+=int(correct[after[n]] and not correct[before[n]])
                    result['loss']+=int(correct[before[n]] and not correct[after[n]])
            for j,other in data.items():
                if j!=g and (not other.get('seed') or other['seed']==d['seed']):continue
                h,f,p,*_=other['greedy'][0]
                z=p+head(h,f)
                changed=int((net.scores(h,f,p,z,threshold=threshold).argmax(1)!=z.argmax(1)).sum())
                if j==g:result['greedy']=changed
                else:
                    result['other']+=len(h)
                    result['drift']+=changed
            reports.append(result)
    return reports


if __name__=='__main__':
    import argparse
    from sts2_grpo_ablation import groups
    torch.set_num_threads(1)
    parser=argparse.ArgumentParser()
    parser.add_argument('--queue-last',action='store_true',help='Stage a restored comparison for the next start')
    if parser.parse_args().queue_last:
        prepare()
        raise SystemExit(0)
    metrics=benchmark(groups())
    for row in metrics:print(row)
    write(OUT/'winner-fit.json',metrics)
