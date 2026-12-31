"""Unified image cache for a single Qwen visual policy over all mouse gestures."""
import hashlib,json,os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch
import numpy as np
from PIL import Image
from sts2_ground_cache import rows_for,DATA,atomic
from sts2_fusion_cache import project,projection,DIR
from sts2_spatial_cache import encoder,read_rgb,version

ROOT=DATA.parents[1]/'outputs/sts2-unified'
SIZE=(384,216)
N=128


def read(name):
    raw=(ROOT/f'act1-{name}.jsonl').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=json.loads((ROOT/'manifest.json').read_bytes())[name]:
        raise ValueError('Manifest mismatch')
    return list(map(json.loads,raw.splitlines()))


def folder(name,rows):
    fingerprint=hashlib.sha256((version(rows)+str(SIZE)+str(N)).encode()+(DIR/'projection.pt').read_bytes()).hexdigest()
    return ROOT/(name+'-'+fingerprint[:16])


def small(im):
    return np.array(im.convert('RGB').resize(SIZE,Image.Resampling.BILINEAR))


def prepare(item):
    path,missing=item
    with Image.open(DATA/path) as im:
        return small(im),read_rgb(im) if missing else None


def cache():
    encode=None
    proj=projection()
    # Core data are first and in the same frozen order as their existing feature files.
    for name in ('val','train','test'):
        rows=read(name)
        core=rows_for(name)
        if [r['image'] for r in rows[:len(core)]]!=[r['image'] for r in core]:raise ValueError('Core order changed')
        dest=folder(name,rows)
        dest.mkdir(exist_ok=True)
        prev=DIR/(name+'-'+version(core)[:16])
        with ThreadPoolExecutor(4) as pool:
            for i in range(0,len(rows),N):
                p=dest/f'{i:06}.pt'
                if p.exists():continue
                items=rows[i:i+N]
                pairs=list(pool.map(prepare,[(r['image'],i+j>=len(core)) for j,r in enumerate(items)]))
                x=torch.from_numpy(np.stack([t[0] for t in pairs]))
                q=[]
                if i<len(core):
                    q.append(torch.load(prev/f'{i:06}.pt',map_location='cpu',weights_only=True))
                images=[t[1] for t in pairs if t[1] is not None]
                if images:
                    if encode is None:encode=encoder('cuda')
                    for start in range(0,len(images),6):
                        q.append(project(encode(images[start:start+6]),proj).half().cpu())
                q=torch.cat(q)
                if len(q)!=len(items) or not torch.isfinite(q).all():raise ValueError('Bad image batch')
                torch.save(dict(x=x,q=q),p.with_suffix('.tmp'))
                os.replace(p.with_suffix('.tmp'),p)
                atomic(ROOT/'cache-progress.json',json.dumps(dict(split=name,seen=i+len(items),total=len(rows))))
                if i%1024==0:print(name,i+len(items),flush=True)
        atomic(dest/'done',str(len(rows)))
        print('complete',name,flush=True)


def data(name):
    rows=read(name)
    dest=folder(name,rows)
    if (dest/'done').read_text()!=str(len(rows)):raise ValueError('Incomplete cache')
    x=torch.empty(len(rows),SIZE[1],SIZE[0],3,dtype=torch.uint8,device='cuda')
    q=torch.empty(len(rows),10,18,256,dtype=torch.float16,device='cuda')
    for i in range(0,len(rows),N):
        values=torch.load(dest/f'{i:06}.pt',map_location='cpu',weights_only=True)
        x[i:i+N].copy_(values['x'])
        q[i:i+N].copy_(values['q'])
    y=torch.tensor([r['action'] for r in rows],device='cuda')
    return x,q,y


if __name__=='__main__':
    torch.set_num_threads(2)
    cache()
