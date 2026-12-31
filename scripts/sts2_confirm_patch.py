"""Train-only template detection of the enabled confirm button, at 256x144."""
from functools import lru_cache
import hashlib
import json
import os

import numpy as np
from sts2_ui_cache import UI, DATA, SUP, key, thumbnail, ui_rows

FILE = UI/'confirm.npz'


def _patch(rgb):
    if rgb.shape[-3:] != (144,256,3) or rgb.dtype != np.uint8:
        raise ValueError('Expected uint8 RGB thumbnails from sts2_ui_cache.thumbnail')
    return rgb[...,99:109,238:253,:].astype(np.float32)


def _cached(name):
    rows = ui_rows(name)
    folder = UI/(name+'-'+key(rows)[:16])
    if json.loads((folder/'complete.json').read_bytes())['key'] != key(rows):
        raise ValueError('Thumbnail cache changed')
    parts = [_patch(np.load(p,mmap_mode='r',allow_pickle=False)) for p in sorted(folder.glob('*.npy'))]
    patches = np.concatenate(parts)
    if len(rows)!=len(patches):
        raise ValueError('Incorrect cache length')
    return rows,patches


def _distance(patches,refs):
    return np.min([np.abs(patches-r).mean(axis=(-3,-2,-1)) for r in refs],axis=0)


def _chroma(patches):
    return np.ptp(patches,axis=-1).mean(axis=(-2,-1))


def make_reference():
    metadata = [r for r in map(json.loads,(SUP/'provenance-train.jsonl').read_bytes().splitlines())
                if r['outcome']=='confirm_upgrade']
    if len(metadata)!=3 or len({r['seed'] for r in metadata})!=3:
        raise ValueError('Expected three distinct verified training seeds')
    actions = {r['image']:r['action'] for r in map(json.loads,(SUP/'act1-train.jsonl').read_bytes().splitlines())}
    refs,targets = [],[]
    for r in metadata:
        path = DATA/r['image']
        if (r['source']!='teacher_mouse' or r['cmd']!=['NConfirmButton:Confirm'] or
                hashlib.sha256(path.read_bytes()).hexdigest()!=r['sha256']):
            raise ValueError('Wrong training provenance')
        y = np.asarray(actions[r['image']],dtype=np.float32)
        edges = np.flatnonzero(np.diff(y[:,2]>=.5))+1
        if y.shape!=(32,4) or y[0,2]>=.5 or len(edges)!=2 or not np.allclose(y[edges[0],:2],y[edges[1],:2]):
            raise ValueError('Expected one stationary click')
        targets.append(y[edges[0],:2])
        refs.append(_patch(thumbnail(path)))
    refs,targets = np.stack(refs),np.stack(targets)
    if not np.allclose(targets,targets[0],atol=1/1080):
        raise ValueError('Inconsistent reference coordinates')
    rows,patches = _cached('train')
    positive = {r['image'] for r in metadata}
    active = np.array([r['image'] in positive for r in rows])
    if active.sum()!=3:
        raise ValueError('Reference missing from training data')
    high = max(_distance(r,np.delete(refs,i,axis=0)) for i,r in enumerate(refs))
    negative = _distance(patches[~active],refs).min()
    # Include grayscale synthetic negatives to rule out desaturated disabled buttons.
    gray = np.repeat(refs.mean(axis=-1,keepdims=True),3,axis=-1)
    gray_min = _distance(gray,refs).min()
    low = min(negative,gray_min)
    if high>=low:
        raise ValueError('Training classes overlap')
    threshold = (high+low)*.5
    chroma = _chroma(refs).min()*.75
    with FILE.with_suffix('.tmp').open('wb') as f:
        np.savez(f,refs=refs,target=targets[0],threshold=threshold,chroma=chroma,
                 train_high=high,train_negative=negative,gray_min=gray_min)
    os.replace(FILE.with_suffix('.tmp'),FILE)
    _load.cache_clear()
    return FILE


@lru_cache(maxsize=1)
def _load():
    with np.load(FILE,allow_pickle=False) as d:
        return d['refs'],d['target'],float(d['threshold']),float(d['chroma'])


def match(image):
    patch = _patch(image)
    refs,target,threshold,chroma = _load()
    if _chroma(patch)>=chroma and _distance(patch,refs)<=threshold:
        return target.copy()
    return None


def check():
    refs,target,threshold,chroma = _load()
    print('threshold',threshold,'chroma',chroma,'target',target)
    for name in ('train','val','suppval','test'):
        rows,patches = _cached(name)
        dist = _distance(patches,refs)
        hit = (dist<=threshold)&(_chroma(patches)>=chroma)
        expected = np.array([any(l.startswith('NConfirmButton:') for l in
                             (DATA/r['image']).with_suffix('.state').read_text().splitlines()) for r in rows])
        print(name,len(rows),'TP',sum(hit & expected),'enabled',sum(expected),
              'FP',sum(hit & ~expected),'nearest negative',dist[~expected].min(),flush=True)
    for batch in sorted((DATA/'flow-pilot').glob('batch-*')):
        if not (batch/'done').exists():
            continue
        n = tp = enabled = fp = 0
        nearest = float('inf')
        for path in sorted(batch.glob('*/*.png')):
            if not path.with_suffix('.state').exists():
                continue
            image = thumbnail(path)
            expected = any(l.startswith('NConfirmButton:') for l in path.with_suffix('.state').read_text().splitlines())
            found = match(image) is not None
            n += 1
            enabled += expected
            tp += found and expected
            fp += found and not expected
            if not expected:
                nearest = min(nearest,_distance(_patch(image),refs))
        print(batch.name,n,'TP',tp,'enabled',enabled,'FP',fp,'nearest negative',nearest,flush=True)


if __name__=='__main__':
    make_reference()
    check()
