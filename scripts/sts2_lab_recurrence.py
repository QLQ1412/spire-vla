"""Offline recurrence diagnostic. No use of the simulator or teacher at prediction."""
from pathlib import Path
import json,torch
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from sts2_hybrid import DATA,LAB,setup,shrink,read,predecessor,small,stream,write
from sts2_lab import endpoints
from collections import Counter

def same(x,z):
    delta=(x.float()-z.float()).abs().mean(3)
    return delta.mean((1,2))+.20*delta.flatten(1).topk(460).values.mean(1)

def loops(x,xy,past):
    score=[]
    for k in range(past.shape[1]):
        idx=past[:,k]
        a=[]
        for i in torch.arange(len(x),device=x.device).split(64):
            a.append(same(x[i],x[idx[i]]))
        metric=torch.cat(a)
        d=((xy-xy[idx]).view(len(x),2,2)*xy.new_tensor([1920,1080])).norm(dim=-1).amax(1)
        score.append(metric.masked_fill((idx<0)|(d>62),1e4))
    return torch.stack(score,1).sort(1).values

def initial():
    levels=[2,3,4,5,6,8,10,12,15]
    out={}
    for name in ['train','val','test']:
        x,y=map(torch.cat,zip(*[(shrink(x.cuda()),endpoints(y.cuda())) for x,q,y in stream(name)]))
        prev=predecessor(read(name))
        order=[prev]
        for i in range(5):order.append(prev[order[-1]].masked_fill(order[-1]<0,-1))
        a=loops(x,y,torch.stack(order,1))
        out[name]={l:[int((a[:,k]<l).sum()) for k in range(2)] for l in levels}
        print(name,out[name],flush=True)
    return out

def get(f):
    with Image.open(f.with_suffix('.png')) as im:x=small(im)
    j=json.loads(f.read_bytes())
    pos=next(r[:2] for r in j['action'] if r[2]>.5)
    return torch.from_numpy(x),torch.tensor(pos+j['action'][-1][:2])

def probe():
    setup()
    out=initial()
    out['pilot']={}
    for d in sorted((DATA/'flow-pilot').glob('batch-639338*/*/')):
        if not (d/'ended').is_file():continue
        files=[p.with_suffix('.json') for p in sorted(d.glob('*.state')) if p.with_suffix('.json').is_file()]
        if len(files)<7:continue
        with ThreadPoolExecutor(4) as pool:
            x,y=map(torch.stack,zip(*pool.map(get,files)))
        x=shrink(x.cuda())
        idx=torch.arange(len(x),device='cuda')
        a=loops(x,y.cuda(),idx[:,None]-idx.new_tensor([1,2,3,4,5,6]))
        status=(d/'ended').read_text().strip()
        r=dict(outcome=status,best_last=float(a[-5:,1].min()),n=len(a),
               triggered={level:torch.where(a[:,1]<level)[0].tolist() for level in [4,6,8,10,12]})
        out['pilot'][d.parent.name]=r
        print(d.parent.name,status,r['n'],round(r['best_last'],1),[len(arr) for arr in r['triggered'].values()],flush=True)
        write(LAB/'recurrence.json',out)
if __name__=='__main__':probe()
