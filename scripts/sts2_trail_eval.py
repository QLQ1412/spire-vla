"""End-to-end evaluation of the actual trail predictor, resuming fixed-seed chunks."""
import json,hashlib
import numpy as np
from sts2_mouse_infer import predictor,decode
from sts2_ground_cache import BASE,rows_for,atomic,key,DATA
from sts2_spatial_eval import scores
from sts2_turn_bank import not_ready
from sts2_ready import wait_needed
from pathlib import Path

WORK=BASE/'trail'
WORK.mkdir(exist_ok=True)


def evaluate(net,name):
    rows=rows_for(name)
    files=['mouse_infer','ui_eval','map','camp','turn_bank','grounded','ready','enemy','hand_attention','ui_flow','reward_support','confirm_patch']
    sha=hashlib.sha256(key(rows).encode())
    for f in files:sha.update(Path(__file__).with_name('sts2_'+f+'.py').read_bytes())
    for p in ['selection.json','map/selection.json','ui/camp.npz','attention/selection.json','enemy/selection.json','ui/turn-bank.npz']:
        sha.update((BASE/p).read_bytes())
    dest=WORK/(name+'-'+sha.hexdigest()[:16])
    dest.mkdir(exist_ok=True)
    pred=[]
    for start in range(0,len(rows),32):
        ck=dest/f'{start:06}.jsonl'
        if not ck.exists():
            data=[]
            for r in rows[start:start+32]:
                path=DATA/r['image']
                out=decode(net(path),[0,0,1920,1080])
                wait=wait_needed(path,out) or not_ready(path,out)
                data.append(dict(image=r['image'],action=out['action'],wait=wait,rejected=out.get('rejected')))
            atomic(ck,''.join(json.dumps(d,allow_nan=False)+'\n' for d in data))
        pred.extend(map(json.loads,ck.read_bytes().splitlines()))
        if start%256==0:print(name,len(pred),flush=True)
    if [r['image'] for r in rows]!=[v['image'] for v in pred]:raise ValueError('Input drift')
    metrics=scores(rows,np.stack([v['action'] for v in pred]))
    waits=sum(v['wait'] for v in pred)
    rejected=sum(bool(v['rejected']) for v in pred)
    atomic(WORK/f'pred-{name}.jsonl',''.join(json.dumps(d,allow_nan=False)+'\n' for d in pred))
    atomic(WORK/f'eval-{name}.json',json.dumps(dict(metrics=metrics,waits=waits,rejected=rejected,cache=dest.name),indent=2))
    print(name,{k:metrics[k]['both_64px'] for k in ['all','click','drag','click/map']},waits,rejected,flush=True)


if __name__=='__main__':
    net=predictor('trail',42)
    for split in ['val','test']:evaluate(net,split)
