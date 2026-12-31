"""Score the two saved policies against exactly the same screenshots and labels."""
import json
import argparse
from collections import Counter
import numpy as np
from sts2_flow_eval import DATA, events
from sts2_unified import ROOT, read, atomic
from sts2_spatial_eval import scores


def load(path):
    rows = list(map(json.loads,path.read_bytes().splitlines()))
    data = {r['image']:r['action'] for r in rows}
    if len(data)!=len(rows):
        raise ValueError('Duplicate image path')
    return data


def hand_matches(rows,data):
    counts=Counter()
    for row in rows:
        path=DATA/row['image']
        cmd=path.with_suffix('.cmd').read_text().split()[1:]
        if not cmd[0].startswith('hand:'):
            continue
        card=cmd[0].split(':')[-1]
        controls={k:np.array([int(x),int(y)]) for k,x,y in map(str.split,path.with_suffix('.state').read_text().splitlines()[1:])}
        a=np.asarray(data[row['image']])
        edges=events(a[:,2]>=.5)
        counts['n']+=1
        if edges is None:
            continue
        start,end=a[list(edges),:2]*[1920,1080]
        same=any(k.startswith('hand:') and k.split(':')[-1]==card and np.linalg.norm(start-xy)<=64
                 for k,xy in controls.items())
        aim=np.linalg.norm(end-controls[cmd[1]])<=64
        counts['same_card']+=int(same)
        counts['same_card_and_target']+=int(same and aim)
    return counts


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--variant',choices=['shared','context','supervised','auxiliary'],default='shared')
    variant=parser.parse_args().variant
    OUT=ROOT/variant
    ep=json.loads((OUT/'selection.json').read_bytes())['epoch']
    old=load(ROOT.parent/'sts2-grounded/focus/pred-test.jsonl')
    new=load(OUT/f'pred-{ep}.jsonl')
    rows=[r for r in read('test') if r['image'] in old]
    if set(old)!={r['image'] for r in rows} or len(rows)!=len(old):
        raise ValueError('Original benchmark incomplete')
    result={'epoch':ep}
    for model,data in [('focus',old),(variant,new)]:
        stats=scores(rows,[data[r['image']] for r in rows])
        stats['hand_matches']=hand_matches(rows,data)
        result[model]=stats
        print(model,stats['all'])
    atomic(OUT/f'paired-{ep}.json',json.dumps(result,indent=2))
