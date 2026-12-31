"""Detect active combat controls from pixels. Supervision comes from prior development runs."""
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
from sts2_ui_cache import thumbnail,ui_rows,UI,DATA,key

FILE=UI/'turn-bank.npz'
DEV='batch-639333045198182023'


def region(rgb):
    return rgb[...,111:126,214:244,:].astype('f')[...,::2,::2,:].reshape(*rgb.shape[:-3],-1)


def examples(batch):
    paths=[]
    labels=[]
    for p in sorted(batch.glob('*/[0-9]*.state')):
        if not p.with_suffix('.png').exists():continue
        lines=p.read_text()
        if 'enemy:' not in lines:continue
        paths.append(p.with_suffix('.png'))
        labels.append('NEndTurnButton:' in lines)
    with ThreadPoolExecutor(3) as pool:
        x=np.stack([region(t) for t in pool.map(thumbnail,paths)])
    return x,np.array(labels)


def centers(x,count):
    out=[x[0]]
    d=np.full(len(x),np.inf)
    for _ in range(min(len(x),count)-1):
        d=np.minimum(d,abs(x-out[-1]).mean(1))
        out.append(x[d.argmax()])
    return np.stack(out)


def scores(x,pos,neg):
    def nearest(a):return abs(x[:,None]-a[None]).mean(-1).min(-1)
    return nearest(pos)-nearest(neg)


def reference(name):
    rows=ui_rows(name)
    folder=UI/(name+'-'+key(rows)[:16])
    mask=np.array([a['action'][np.argmax(np.array(a['action'])[:,2]>.5)][1]>.90
                   or abs(a['action'][-1][1]*1080-891)<2 for a in rows])
    return np.concatenate([region(np.load(p)) for p in sorted(folder.glob('*.npy'))])[mask]


def build():
    x,y=examples(DATA/'flow-pilot'/DEV)
    train=reference('train')
    # A recorded drag can start with the button still fading in. Use the
    # development game's paired visible/hidden frames for both classes.
    pos=centers(x[y],80)
    neg=centers(x[~y],64)
    d=np.concatenate([scores(a,pos,neg) for a in np.array_split(train,100)])
    # Prefer sending a gesture when evidence of a transition is ambiguous.
    threshold=1.
    np.savez(FILE,pos=pos,neg=neg,threshold=threshold)
    print('dev',len(x),sum(y),'threshold',threshold,'train waits',sum(d>threshold),flush=True)
    for name in ('val','test'):
        a=reference(name)
        d=np.concatenate([scores(b,pos,neg) for b in np.array_split(a,20)])
        print(name,len(a),'waits',sum(d>threshold),flush=True)
    for batch in sorted((DATA/'flow-pilot').glob('batch-*')):
        if not (batch/'settings.json').exists() or json.loads((batch/'settings.json').read_bytes())['model']!='focus':continue
        a,b=examples(batch)
        hidden=np.concatenate([scores(z,pos,neg) for z in np.array_split(a,20)])>threshold
        print(batch.name,'wait on inactive',sum(hidden&~b),sum(~b),'wait on active',sum(hidden&b),sum(b),flush=True)


@lru_cache(maxsize=1)
def bank():
    with np.load(FILE,allow_pickle=False) as f:return f['pos'],f['neg'],float(f['threshold'])


def not_ready(path,answer):
    down=next((e for e in answer['events'] if e['kind']=='down'),None)
    if down is None:return False
    _,_,w,h=answer['viewport']
    if down['y']/h<.90:return False
    end=answer['events'][-1]
    if np.hypot((down['x']-end['x'])/w,(down['y']-end['y'])/h)<.15:return False
    pos,neg,threshold=bank()
    return bool(scores(region(thumbnail(path))[None],pos,neg)[0]>threshold)


if __name__=='__main__':build()
