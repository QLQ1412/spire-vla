"""Bounded visual training data from normal play and one paired trial per run."""
import os
import torch
from sts2_online_env import OUT
from sts2_online_rank import pack
from sts2_state_credit import labels


ROOT=OUT/'main-effects'
SLOTS=48


def cached():
    result={}
    for path in ROOT.glob('??.pt'):
        d=torch.load(path,map_location='cpu',weights_only=True)
        result[d['node']]=d
    return result


def archive(trace,tags,seed,node,group):
    keep=[i for i,t in enumerate(tags) if t and t['damage'] is not None]
    if not keep:return 0
    ROOT.mkdir(exist_ok=True,parents=True)
    target=ROOT/f'{node%SLOTS:02}.pt'
    tmp=target.with_suffix('.tmp')
    # No screenshots, actions, map snapshots, RNG state or live tensors.
    rows=[trace.records[i][0] for i in keep]
    torch.save(dict(node=node,seed=seed,group=group,branches=pack([rows]),
                    labels=[[tags[i] for i in keep]]),tmp)
    os.replace(tmp,target)
    return len(keep)


def review(s,trace,head,seed,prefix,result,fast_drag):
    """The played node is control 1. Verify only on a restored copy of its map."""
    from sts2_visual_effects import propose
    if (not trace or (result.get('entry') or {}).get('room')!='CombatRoom'
            or result['reason'] not in ('map_return','death','act1_complete')):return
    tags=labels(trace)
    count=archive(trace,tags,seed,s['nodes'],s['groups'])
    stats=s.setdefault('main_effects',dict(fights=0,rows=0,eligible=0,trials=0))
    stats['fights']+=1
    stats['rows']+=count
    if (not count or result['trigger'] or result['reason']!='map_return' or result['loss']<3
            or not prefix or result.get('visual_switches') or result.get('refreshes')
            or s.get('pending') or s.get('verify') or stats.get('last_seed')==seed):return
    stats['eligible']+=1
    pair=propose(trace,head,seed,s['groups']+1,main_tags=tags)
    if not pair:return
    patch,info=pair
    replay=trace.fork(info)
    if replay['actions'][:len(prefix)]!=prefix:return
    replay['actions']=replay['actions'][len(prefix):]
    info.update(matcher='main_effect',node=s['nodes'])
    s['verify']=dict(before=s['before'],result=result,prefix=prefix,seed=seed,variant='local_rank',
                     baseline=result,patch=patch,proposal=info,paired_prefix=replay,
                     next_turn=trace.next_turn_key(info['frame']),fast_drag=fast_drag)
    stats['trials']+=1
    stats['last_seed']=seed
    print('main effect trial',info,flush=True)
