"""Make a paired, per-seed summary for all joint policies."""
import json
from pathlib import Path
import numpy as np
from sts2_unified import ROOT,read,atomic
from sts2_unified_compare import load
from sts2_mouse_infer import decode


def metadata(d):
    s=json.loads((d/'selection.json').read_bytes())
    assert len(s['history'])==12
    return s['epoch'],s['history'][str(s['epoch'])]


def points(x):
    a=np.array(x)
    return a[[(a[:,2]>=.5).argmax(),-1],:2]*[1920,1080]


def main():
    audit=list(map(json.loads,(ROOT/'audit-test.jsonl').read_bytes().splitlines()))
    rows=read('test')
    assert [r['image'] for r in rows]==[r['image'] for r in audit]
    ids=np.array([r['seed'] for r in audit])
    replay=json.loads((ROOT/'replay.json').read_bytes())
    summary={}
    for k in ('shared','context','auxiliary','supervised'):
        d=ROOT/k
        ep,val=metadata(d)
        preds=load(d/f'pred-{ep}.jsonl')
        stats=json.loads((d/f'test-{ep}.json').read_bytes())
        paired=json.loads((d/f'paired-{ep}.json').read_bytes())[k]
        hits=np.array([np.linalg.norm(points(r['action'])-points(preds[r['image']]),axis=1).max()<=64
                       and 'rejected' not in decode(preds[r['image']],(0,0,1920,1080)) for r in rows])
        assert hits.sum()==stats['hit']
        if k=='shared':baseline=hits
        delta=hits.astype(int)-baseline.astype(int)
        details={s:dict(n=int(sum(ids==s)),delta=int(delta[ids==s].sum())) for s in sorted(set(ids))}
        fresh=sum(r[k]['card_target'] for r in replay.values())
        print(k,ep,val['hit'],stats['hit'],stats['drag_hit'],paired['hand_matches'],fresh,[r['delta'] for r in details.values()])
        summary[k]=dict(epoch=ep,val=val,test=stats,common=paired['all']['both_64px'],hand=paired['hand_matches'],
                        replay=fresh,seed_comparison=details)
    atomic(ROOT/'summary.json',json.dumps(summary,indent=2))


if __name__=='__main__':main()
