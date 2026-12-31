"""Calibrate on validation, evaluate separately on the eight held-out seeds."""
import argparse
import hashlib
import json
import numpy as np
import torch
from sts2_ground_cache import BASE,OUT,rows_for,atomic
from sts2_grounded import Grounded,images
from sts2_spatial_eval import scores
from sts2_mouse_infer import decode


def drags(actions):
    pressed=actions[:,:,2]>.5
    down=actions[np.arange(len(actions)),pressed.argmax(1),:2]
    return np.linalg.norm((actions[:,-1,:2]-down)*[1920,1080],axis=1)>200


def load(epoch):
    model=Grounded()
    state=torch.load(BASE/f'epoch-{epoch}.pt',weights_only=True,map_location='cpu')
    model.load_state_dict(state['model'])
    return model.cuda().eval()


def selected():
    config=json.loads((BASE/'selection.json').read_bytes())
    if hashlib.sha256((BASE/f"epoch-{config['epoch']}.pt").read_bytes()).hexdigest()!=config['sha256']:
        raise ValueError('Checkpoint changed')
    return load(config['epoch'])


def evaluate(name):
    rows=rows_for(name)
    features=images(name,rows)
    predfile=OUT.parent/'sts2-spatial'/f'prior-pred-{name}.jsonl'
    ref={r['image']:r['action'] for r in map(json.loads,predfile.read_bytes().splitlines())}
    orig=np.array([ref[r['image']] for r in rows])
    mask=drags(orig)
    inputs=features[torch.from_numpy(mask).cuda()]
    epochs=sorted(int(p.stem.split('-')[1]) for p in BASE.glob('epoch-*.pt'))
    if name=='test':
        epochs=[json.loads((BASE/'selection.json').read_bytes())['epoch']]
    best=None
    history={}
    for epoch in epochs:
        net=load(epoch) if name=='val' else selected()
        pred=orig.copy()
        pred[mask]=torch.cat([net.sample(x) for x in inputs.split(64)]).cpu().numpy()
        metrics=scores(rows,pred)
        accepted=np.array(['rejected' not in decode(a,(0,0,1920,1080)) for a in pred])
        m=metrics['drag']
        score=m['both_32px']+m['both_64px']-2*(1-accepted[mask].mean())
        print(name,epoch,'all64',metrics['all']['both_64px'],'drag32/64',m['both_32px'],m['both_64px'],
              'enemy',metrics['drag/hand->enemy']['both_64px'],'rejected',int((~accepted).sum()),flush=True)
        history[epoch]=dict(score=score,metrics=metrics,rejected=int((~accepted).sum()))
        if best is None or best[0]<score:best=(score,epoch,pred)
    score,epoch,pred=best
    if name=='val':
        digest=hashlib.sha256((BASE/f'epoch-{epoch}.pt').read_bytes()).hexdigest()
        atomic(BASE/'selection.json',json.dumps(dict(epoch=epoch,score=score,sha256=digest)))
    atomic(BASE/f'eval-{name}.json',json.dumps(dict(selected=epoch,history=history),indent=2))
    atomic(BASE/f'pred-{name}.jsonl',''.join(json.dumps(dict(image=r['image'],action=a.tolist()),
            allow_nan=False)+'\n' for r,a in zip(rows,pred,strict=True)))


if __name__=='__main__':
    torch.set_num_threads(2)
    p=argparse.ArgumentParser()
    p.add_argument('split',choices=['val','test'])
    evaluate(p.parse_args().split)
