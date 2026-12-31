"""Test the bounded observation memory against the frozen policy, before any game."""
import json,torch,numpy as np
from sts2_hybrid import LAB,DATA,load,setup,save,sha,verify,write,decode,steady_click,read,predecessor,shrink
from sts2_lab import endpoints
from sts2_combat_grpo import vision

def pick(y):
    d=decode(steady_click(y[0].cpu().numpy()),(0,0,1920,1080))
    if 'rejected' in d:raise RuntimeError(d['rejected'])
    return [[a['x'],a['y']] for a in d['events'] if a['kind'] in ('down','up')]

@torch.no_grad()
def evaluate(net,tag):
    from sts2_unified_cache import data
    x,q,y=data(tag)
    rows=read(tag)
    idx=predecessor(rows).tolist()
    previous=shrink(x)
    # Process batches without memory, then replay the same visual history sequentially.
    from sts2_lab import split
    from sts2_lab_rank import propose
    import torch.nn.functional as F
    items=[]
    for ids in torch.arange(len(x),device=x.device).split(16):
        z=x[ids];b=q[ids]
        fields=split(net.base,z,b)
        h,xy,score,_,_=propose(net.base,z,b,fields)
        risk=net.risk.likelihood(z,fields[0])
        fail=F.grid_sample(risk.view(-1,1,54,96),xy[:,:,:2].unsqueeze(2)*2-1,align_corners=False)[:,0,:,0]
        adj=score+(1-fail).clamp_min(1e-6).log()
        loc=xy[torch.arange(len(z),device=x.device),adj.argmax(1)]
        last=torch.tensor(idx,device=x.device)[ids]
        before=previous[last].clone()
        before[last<0]=0
        _,_,kind=net.step(z,b,before)
        items.extend(zip(loc.split(1),xy.split(1),adj.split(1),fail.split(1),kind.split(1)))
    past={}
    changed=[]
    for i in sorted(range(len(x)),key=lambda i:rows[i]['image']):
        net.recent=past.get(idx[i],[])
        if idx[i]>=0:assert idx[i] in past
        if items[i][-1].item()!=0:
            # Only regular proposals receive retry corrections. Other pages contribute no repeat.
            net.recent=(net.recent+[(previous[i:i+1],torch.full_like(items[i][0],-1))])[-6:]
        else:
            alt=net.retry(previous[i:i+1],*items[i])
            if not torch.equal(alt,items[i][0]):changed.append(i)
        past[i]=net.recent
    net.reset()
    return changed

@torch.no_grad()
def run():
    setup()
    ref=LAB/'calibrated.hybrid.pt'
    net=load(ref)
    net.register_buffer('cycle_threshold',torch.tensor(6.,device='cuda'))
    dest=LAB/'retry.hybrid.pt'
    save(dest,net)
    net=load(dest)
    out=dict(sha=sha(dest),source=sha(ref),replays={})
    for name in ('val','test'):
        out[name]=verify(net,name)
        out[name]['changes']=evaluate(net,name)
        print(name,out[name],flush=True)
        write(LAB/'retry.json',out)
    torch.cuda.empty_cache()
    embed=vision()
    for batch,s in json.loads((LAB/'recurrence.json').read_bytes())['pilot'].items():
        if not s['triggered']['6']:continue
        folder=next((DATA/'flow-pilot'/batch).glob('*/'),None)
        if not folder:continue
        files=[p for p in sorted(folder.glob('*.state')) if p.with_suffix('.json').is_file()]
        net.reset()
        actions=[]
        for p in files[-9:]:
            x,q=embed(p.with_suffix('.png'))
            old=net.retries
            path=net.sample(x,q)
            if old!=net.retries:actions.append([p.stem,pick(path)])
        net.reset()
        assert not net.recent and net.prev is None
        out['replays'][batch]=actions
        print(batch,actions,flush=True)
        write(LAB/'retry.json',out)

if __name__=='__main__':run()
