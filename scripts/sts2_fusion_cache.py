"""Project frozen Qwen features using train-only principal components."""
import json,os
import torch
import torch.nn.functional as F
from sts2_ground_cache import DATA,BASE,rows_for,key,atomic
from sts2_spatial_cache import cache_dir,CHUNK,encoder,read_rgb,version

DIR=BASE/'fusion'
DIR.mkdir(exist_ok=True)


def chunks(rows,name):
    if name=='finish':
        encode=encoder('cuda')
        for i in range(0,len(rows),16):
            yield i,torch.cat([encode([read_rgb(DATA/r['image']) for r in rows[j:min(j+4,len(rows))]])
                                  for j in range(i,min(i+16,len(rows)),4)])
        return
    folder=cache_dir(name,rows)
    for i in range(0,len(rows),CHUNK):
        a=torch.load(folder/f'{i:06}.pt',map_location='cpu',weights_only=True)
        if a['images']!=[r['image'] for r in rows[i:i+CHUNK]]:raise ValueError('Wrong feature cache')
        yield i,a['features'].cuda()


def fit(rows):
    total=0
    sx=torch.zeros(2048,device='cuda')
    gram=torch.zeros((2048,2048),device='cuda')
    for i,t in chunks(rows,'train'):
        if i>=1536:break
        v=F.normalize(t.float().reshape(-1,2048),dim=-1)
        sx+=v.sum(0)
        gram.addmm_(v.T,v)
        total+=len(v)
    mu=sx/total
    cov=gram/total-mu[:,None]*mu[None]
    ev,vec=torch.linalg.eigh(cov.cpu())
    print('variance',float(ev[-256:].sum()/ev.sum()),flush=True)
    torch.save(dict(mean=mu.cpu(),matrix=vec[:,-256:]/ev[-256:].clamp_min(1e-8).sqrt(),
                    train=version(rows)),DIR/'projection.tmp')
    os.replace(DIR/'projection.tmp',DIR/'projection.pt')


def project(t,projection):
    return ((F.normalize(t.float(),dim=-1)-projection['mean'])@projection['matrix']).clamp(-8,8)


def projection():
    d=torch.load(DIR/'projection.pt',map_location='cpu',weights_only=True)
    return {k:d[k].cuda() for k in ['mean','matrix']}


def build(name):
    rows=rows_for(name)
    dest=DIR/(name+'-'+version(rows)[:16])
    dest.mkdir(exist_ok=True)
    if (dest/'done').exists():return
    p=projection()
    for i,x in chunks(rows,name):
        path=dest/f'{i:06}.pt'
        if path.exists():continue
        y=project(x,p)
        if not torch.isfinite(y).all():raise ValueError('Nonfinite features')
        torch.save(y.half().cpu(),path.with_suffix('.tmp'))
        os.replace(path.with_suffix('.tmp'),path)
    atomic(dest/'done',key(rows))
    print('cached',name,len(rows),flush=True)


def load(name,rows,ids):
    dest=DIR/(name+'-'+version(rows)[:16])
    if (dest/'done').read_text()!=key(rows):raise ValueError('Feature version mismatch')
    out=[]
    for path in sorted(dest.glob('*.pt')):
        x=torch.load(path,map_location='cpu',weights_only=True)
        start=int(path.stem)
        take=ids[(ids>=start)&(ids<start+len(x))]-start
        out.append(x[take].cuda())
    assert sum(map(len,out))==len(ids) and torch.equal(ids,ids.sort().values)
    return torch.cat(out)


if __name__=='__main__':
    torch.set_num_threads(3)
    if not (DIR/'projection.pt').exists():fit(rows_for('train'))
    for name in ['train','val','test','finish']:build(name)
