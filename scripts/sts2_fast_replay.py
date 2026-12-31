"""Fast batched combat ranking replay. Input states come from teacher trajectories, not policy rollouts."""
import argparse,json,time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from sts2_ground_cache import BASE,DATA,crop,atomic,rows_for
from sts2_flow_eval import seeds
from sts2_hand_attention import selected as hard
from sts2_ground_eval import selected as conv
from sts2_distill import selected as soft
from sts2_enemy import selected as enemy_head
from sts2_vote import Vote
from sts2_draw_gate import load as gated
from sts2_draw_train import selected as draw_model
from sts2_samples import boundaries
from sts2_mouse_audit import validate

WORK=BASE/'fast'
WORK.mkdir(exist_ok=True)


def loadrow(p):
    lines=p.with_suffix('.state').read_text().splitlines()
    cmd=p.with_suffix('.cmd').read_text().split()[1:]
    header=lines[0].split()
    hand={int(x):k.split(':')[-1] for k,x,y in map(str.split,lines[1:]) if k.startswith('hand:')}
    enemies={k:(int(x),int(y)) for k,x,y in map(str.split,lines[1:]) if k.startswith('enemy:') or k=='playzone'}
    return dict(card=cmd[0].split(':')[-1],aim=cmd[1],hand=hand,enemies=enemies,health=int(header[3]),
                energy=int(header[6]),floor=int(header[1]),image=str(p.relative_to(DATA)))


def evaluate(truth,actions):
    counts=Counter()
    confusions=Counter()
    fail=[]
    for r,a in zip(truth,actions,strict=True):
        point=a[np.argmax(a[:,2]>.5),:2]*[1920,1080]
        up=a[-1,:2]*[1920,1080]
        slot=min(r['hand'],key=lambda x:abs(x-point[0]))
        card=r['hand'][slot] if abs(slot-point[0])<=64 else 'miss'
        aim=min(r['enemies'],key=lambda k:np.linalg.norm(up-r['enemies'][k]))
        if np.linalg.norm(up-r['enemies'][aim])>64:aim='miss'
        same=card==r['card']
        match=same and aim==r['aim']
        counts['n']+=1
        counts['same_card']+=int(same)
        counts['card_target']+=int(match)
        counts['target_given_card_miss']+=int(same and not match)
        if r['health']<=50:
            counts['hp50']+=1
            counts['hp50_hit']+=int(match)
        if not same:confusions[(r['card'],card)]+=1
        if not match:fail.append([r['image'],r['card'],card,r['aim'],aim])
    return dict(counts=counts,confusion=confusions.most_common(8),errors=fail)


def rows(folder):
    d=DATA/folder
    if not (d/'ended').exists():raise ValueError('Only completed runs')
    seed=(d/'started').read_text().strip()
    previous=set.union(*(seeds(rows_for(n)) for n in ['train','val','test']))
    if seed in previous:raise ValueError('Not an unseen seed')
    candidates=list(map(json.loads,(d/'flow-v2.jsonl').read_bytes().splitlines()))
    paths=[d/r['image'] for r in candidates if (d/r['image']).with_suffix('.cmd').read_text().split()[1].startswith('hand:')]
    if not paths:raise ValueError('No verified hand gestures')
    files=sorted(d.glob('*.ack'),key=lambda p:int(p.with_suffix('.meta').read_text().split()[0]))
    spans=boundaries(d)
    extra=[]
    seen=set(paths)
    for p,q in zip(files,files[1:]):
        if p.with_suffix('.png') in seen or not p.with_suffix('.decision').exists():continue
        if not p.with_suffix('.cmd').read_text().split()[1].startswith('hand:'):continue
        try:
            validate(p,q,extended=True,spans=spans,draws=True)
            extra.append(p.with_suffix('.png'))
        except (ValueError,KeyError,IndexError,OSError):continue
    print(seed,'original',len(paths),'additional',len(extra),flush=True)
    paths.extend(extra)
    return seed,paths


def run(folder):
    seed,paths=rows(folder)
    start=time.monotonic()
    truth=[loadrow(p) for p in paths]
    with ThreadPoolExecutor(4) as pool:x=torch.from_numpy(np.stack(list(pool.map(crop,paths)))).cuda()
    enemy=enemy_head()
    results={}
    for name,create in [('focus',hard),('soft',soft),('draw',draw_model),('gated',gated),('draw_hard',lambda:draw_model(True))]:
        model=create()
        actions=torch.cat([model.sample(a,enemy=enemy) for a in x.split(48)]).cpu().numpy()
        result=evaluate(truth,actions)
        print(name,dict(result['counts']),result['confusion'][:2],flush=True)
        results[name]=result
    report=dict(seed=seed,seconds=time.monotonic()-start,folder=folder,results=results)
    print('seconds',report['seconds'])
    atomic(WORK/f'{seed}-draw.json',json.dumps(report,indent=2))


if __name__=='__main__':
    torch.set_num_threads(2)
    p=argparse.ArgumentParser()
    p.add_argument('folder',nargs='+')
    for folder in p.parse_args().folder:run(folder)
