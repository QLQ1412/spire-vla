"""Evaluate the screen-only UI route with exactly the same gate used live."""
import argparse
import json
import numpy as np
import torch
from sts2_ui_cache import BASE,UI,ui_rows,atomic
from sts2_ui_flow import load_ui,tensors
from sts2_mouse_infer import decode
from sts2_spatial_eval import scores


def route(net,x,reachable=None,names=None):
    p,actions=net.predict(x)
    # Uncertain screens use the existing model. No controls or game state required.
    keep=(p[:,0]<.1) & (p[:,1:].max(1).values>.7)
    if reachable is not None:
        ids=torch.where(keep & (p.argmax(1)==names.index('map')))[0]
        if len(ids):
            target,changed=reachable.refine(x[ids],actions[ids,-1,:2])
            if changed.any():
                actions=actions.clone()
                actions[ids[changed]]=net.predict(x[ids[changed]],target[changed])[1]
    keep,actions=keep.cpu().numpy(),actions.cpu().numpy()
    for i in np.flatnonzero(keep):
        check=decode(actions[i],[0,0,1920,1080])
        if 'rejected' in check or any(e['y']<130 for e in check['events'] if e['kind']!='move'):
            keep[i]=False
    return keep,actions


def evaluate(name):
    rows=ui_rows(name)
    ref={r['image']:r['action'] for r in map(json.loads,(BASE/f'pred-{name}.jsonl').read_bytes().splitlines())}
    prev=np.array([ref[r['image']] for r in rows])
    x=tensors(name,rows,np.ones(len(rows),bool))
    net,names=load_ui()
    mask,new=map(np.concatenate,zip(*(route(net,part) for part in x.split(64))))
    pred=prev.copy()
    pred[mask]=new[mask]
    counts=sum('rejected' in decode(a,[0,0,1920,1080]) for a in pred)
    metrics=scores(rows,pred)
    old=scores(rows,prev)
    for k in ('all','click','drag','click/map','click/reward','click/card','click/event'):
        print(k,[(m[k]['both_32px'],m[k]['both_64px']) for m in (old,metrics)])
    print('UI decisions',mask.sum(),'rejected',counts)
    atomic(UI/f'eval-{name}.json',json.dumps(dict(metrics=metrics,rejected=counts,ui=int(mask.sum())),indent=2))
    atomic(UI/f'pred-{name}.jsonl',''.join(json.dumps(dict(image=r['image'],action=a.tolist()),
         allow_nan=False)+'\n' for r,a in zip(rows,pred,strict=True)))


if __name__=='__main__':
    torch.set_num_threads(2)
    p=argparse.ArgumentParser()
    p.add_argument('split',choices=['val','test'])
    evaluate(p.parse_args().split)
