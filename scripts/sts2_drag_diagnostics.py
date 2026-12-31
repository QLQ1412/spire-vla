"""Offline geometric diagnostics for mouse trajectories, without model inference.

Only reference hand actions are scored. A hit is proximity to a recorded
center, not a Godot hit test. A geometrically compatible move may still be
illegal (cost, enemy status, card effects) or strategically undesirable.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from math import dist
from pathlib import Path

import numpy as np
from sts2_flow_eval import DATA, OUT, atomic, split, seeds, events
from sts2_mouse_infer import decode

DEST = OUT.parent / 'sts2-diagnostics'


def commands(row):
    return (DATA/row['image']).with_suffix('.cmd').read_text(encoding='utf8').split()[1:]


def card(key):
    return key.split(':')[2]


def kind(key):
    return key.split(':')[0] if key else None


def infer_types(train):
    counts = defaultdict(Counter)
    for row in train:
        cmd = commands(row)
        if kind(cmd[0])=='hand':
            counts[card(cmd[0])][kind(cmd[1])] += 1
    return counts, {c:next(iter(v)) for c,v in counts.items() if len(v)==1}


def nearest(point,controls,radius):
    if not controls:
        return None
    key = min(controls,key=lambda k:dist(point,controls[k]))
    return key if dist(point,controls[key])<=radius else None


def score(down,up,cmd,hand,targets,types,radius,reference):
    a,b = cmd
    held = nearest(down,hand,radius) if down is not None else None
    released = nearest(up,targets,radius) if up is not None else None
    chosen = card(held) if held else None
    required = types.get(chosen)
    compatible = bool(required and required==kind(released))
    same = chosen==card(a)
    exact = bool(down is not None and dist(down,reference[0])<=radius and dist(up,reference[1])<=radius)
    if down is None:
        outcome = 'rejected'
    elif not held:
        outcome = 'miss_hand'
    elif not required:
        outcome = 'unknown_type'
    elif not released:
        outcome = 'miss_target'
    elif not compatible:
        outcome = required+'_to_'+kind(released)
    elif not same:
        outcome = 'compatible_other_card'
    elif released!=b:
        outcome = 'same_card_other_target'
    else:
        outcome = 'same_card_and_target'
    return dict(held=held,release=released,expected_type=required,outcome=outcome,
                hits=dict(any_hand=bool(held),teacher_slot=held==a,same_card=same,
                          any_target=bool(released),same_target_type=kind(released)==kind(b),
                          teacher_target=released==b,same_card_target=same and released==b,
                          compatible=compatible,exact=exact))


def summarize(rows):
    counts = Counter()
    for row in rows:
        counts.update(row['hits'])
    return dict(n=len(rows),hits=counts,rates={k:round(v/len(rows),5) for k,v in counts.items()},
                outcomes=Counter(r['outcome'] for r in rows))


def run(name,predictions):
    train,val = split('train'),split('val')
    if name=='test':
        data = (OUT/'holdout.jsonl').read_bytes()
        if hashlib.sha256(data).hexdigest()!=json.loads((OUT/'holdout-report.json').read_bytes())['sha256']:
            raise ValueError('Test manifest changed')
        rows = list(map(json.loads,data.splitlines()))
        if seeds(rows) & (seeds(train)|seeds(val)):
            raise ValueError('Test leakage')
    else:
        rows = val
    raw = predictions.read_bytes()
    inputs = list(map(json.loads,raw.splitlines()))
    index = {r['image']:r.get('action',r.get('prediction')) for r in inputs}
    if len(inputs)!=len(rows) or set(index)!={r['image'] for r in rows}:
        raise ValueError('Expected one prediction per frozen image')
    counts,types = infer_types(train)
    grouped = defaultdict(list)
    details = []
    for row in rows:
        cmd = commands(row)
        if kind(cmd[0])!='hand':
            continue
        p = DATA/row['image']
        lines = p.with_suffix('.state').read_text().splitlines()
        size = list(map(int,p.with_suffix('.meta').read_text().split()[1:3]))
        controls = {key:(int(x),int(y)) for key,x,y in map(str.split,lines[1:])}
        hand = {k:v for k,v in controls.items() if kind(k)=='hand'}
        targets = {k:v for k,v in controls.items() if kind(k) in ('enemy','playzone')}
        truth = np.asarray(row['action'])
        edges = events(truth[:,2]>=.5)
        if any(dist(truth[i,:2]*size,controls[k])>2 for i,k in zip(edges,cmd,strict=True)):
            raise ValueError('Reference target mismatch '+str(p))
        a = np.asarray(index[row['image']],dtype=float)
        rejected = decode(a,[0,0,*size]).get('rejected')
        down = up = None
        if not rejected:
            i,j = events(a[:,2]>=.5)
            if min(a[i,1],a[j,1])<.12:
                rejected='top bar'
            else:
                down,up = (a[[i,j],:2]*size).tolist()
        for radius in (32,64,96):
            metric = score(down,up,cmd,hand,targets,types,radius,truth[list(edges),:2]*size)
            grouped[f'all_{radius}px'].append(metric)
            if radius!=64:
                continue
            for key in ('reference/'+kind(cmd[1]),'card/'+card(cmd[0]),
                        'required/'+str(metric['expected_type']),'enemies/'+str(sum(kind(k)=='enemy' for k in targets)),
                        'hand_size/'+str(len(hand))):
                grouped[key].append(metric)
            if int(lines[0].split()[1])==17:
                grouped['boss'].append(metric)
            details.append(dict(image=row['image'],command=cmd,down=down,up=up,
                                rejection=rejected,**metric))
    digest = hashlib.sha256(raw).hexdigest()
    report = dict(split=name,predictions=str(predictions.resolve()),sha256=digest,
                  target_counts_train=counts,groups={k:summarize(v) for k,v in grouped.items()})
    DEST.mkdir(exist_ok=True,parents=True)
    prefix = f'{name}-{predictions.parent.name}-{predictions.stem}-{digest[:8]}'
    atomic(DEST/(prefix+'.json'),json.dumps(report,indent=2))
    atomic(DEST/(prefix+'.jsonl'),''.join(json.dumps(d)+'\n' for d in details))
    print(prefix,report['groups']['all_64px'])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split',choices=['val','test'],required=True)
    parser.add_argument('--predictions',type=Path,nargs='+',required=True)
    args = parser.parse_args()
    for path in args.predictions:
        run(args.split,path)
