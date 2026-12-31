"""Validation selection separated from held-out reporting. Fixed click and drag metric."""
import argparse,time,math,json
import numpy as np
import torch
from torch import nn
from sts2_lab import (teacher,LAB,BASE,setup,read,data,load_tiny,measure,split,release,
                      integrate,fuse,sha,write,endpoints)
from sts2_lab_rank import Judge,Policy
from sts2_mouse_infer import steady_click,decode
from sts2_unified_compare import hand_matches
from sts2_unified_cache import DATA,small,ROOT
from PIL import Image

class Blend(nn.Module):
    def __init__(self,models,steps=16):
        super().__init__()
        self.members=nn.ModuleList(models)
        self.steps=steps
    @torch.inference_mode()
    def sample(self,x,q=None):
        net=self.members[0]
        fine,mid,vis=split(net,x,q)
        features=[fuse(net,fine,mid,vis)]
        for other in self.members[1:]:
            # Students share all policy weights and differ only in the spatial encoder.
            v=other.student(mid) if hasattr(other,'student') else other.qwen(q.permute(0,3,1,2).float())
            features.append(fuse(net,fine,mid,v))
        avg=lambda parts:torch.stack(parts).mean(0)
        press=net.location(avg([d for _,_,d in features]))
        up=avg([release(net,h,f,press) for h,f,_ in features])
        target=torch.cat([press,net.location(up)],1)
        return integrate(net,avg([h for h,_,_ in features]),target,self.steps)

def ranknet(net,name):
    meta=json.loads((LAB/(name+'-rank.json')).read_bytes())
    assert meta['sha']==sha(LAB/(name+'.pt'))
    judge=Judge().cuda()
    judge.load_state_dict(torch.load(LAB/(name+'-rank.pt'),map_location='cpu',weights_only=True))
    return Policy(net,judge.eval(),meta['selected']['amount'])

def build_net(base,key):
    if key=='qwen':return base
    if key.endswith('-rank'):return ranknet(load_tiny(base,key[:-5]),key[:-5])
    names,_,steps=key.partition('/')
    return Blend([base if n=='qwen' else load_tiny(base,n) for n in names.split('+')],int(steps or 16)).eval()

def compare(names):
    setup()
    base=teacher()
    v=data('val')
    report={}
    for key in names:
        m=build_net(base,key)
        res,pred=measure(m,v)
        if key=='qwen':ref=pred
        res['mean_abs_xy_px']=round(float(np.abs((pred[:,:,:2]-ref[:,:,:2])*[1920,1080]).mean()),3)
        print(key,res,flush=True)
        report[key]=res
    write(LAB/'val-comparison.json',report)

def lock():
    vals=json.loads((LAB/'val-comparison.json').read_bytes())
    candidates=[]
    for key,metrics in vals.items():
        if 'qwen' in key or key.endswith('-rank') or metrics['rejected']:continue
        # Charge one validation hit per extra branch, break ties by shorter flow.
        n=key.count('+')+1
        steps=int(key.split('/')[1]) if '/' in key else 16
        # Keep at least four evaluations of the nonlinear velocity field in live trials.
        if steps<4:continue
        candidates.append((metrics['hit']-n,-steps,-n,key))
    winner=max(candidates)[-1]
    choices=list(dict.fromkeys(['qwen','hard-42','feature-42','kd-42','kd-42-rank',winner]))
    keys={name for k in choices for name in k.split('/')[0].split('+') if name!='qwen'}
    hold=dict(choices=choices,winner=winner,baseline=sha(BASE),weights={k:sha(LAB/(k+'.pt')) for k in keys},
              val={k:vals[k] for k in choices})
    p=LAB/'lock.json'
    if p.exists() and json.loads(p.read_bytes())!=hold:raise RuntimeError('Already locked')
    write(p,hold)
    print('locked',choices,winner)

def locked():
    meta=json.loads((LAB/'lock.json').read_bytes())
    if meta['baseline']!=sha(BASE) or any(sha(LAB/(k+'.pt'))!=v for k,v in meta['weights'].items()):
        raise RuntimeError('Weights changed')
    return meta

def test():
    meta=locked()
    setup()
    base=teacher()
    rows=read('test')
    audit=list(map(json.loads,(ROOT/'audit-test.jsonl').read_bytes().splitlines()))
    report={}
    ds=data('test')
    for key in meta['choices']:
        policy=build_net(base,key)
        stats,pred=measure(policy,ds)
        def xy(a):
            return np.stack([a[np.arange(len(a)),(a[:,:,2]>=.5).argmax(1),:2],a[:,-1,:2]],1)
        hit=(np.linalg.norm((xy(pred)-xy(ds[-1].cpu().numpy()))*[1920,1080],axis=-1).max(1)<=64)
        hit &= np.array(['rejected' not in decode(a,(0,0,1920,1080)) for a in pred])
        if key=='qwen':ref=hit
        assert int(hit.sum())==stats['hit']
        cards=hand_matches(rows,{r['image']:a for r,a in zip(rows,pred,strict=True)})
        boss=[i for i,r in enumerate(audit) if r['floor']==17 and r['kind']=='drag']
        grouped={}
        for seed in sorted({r['seed'] for r in audit}):
            ids=[i for i,r in enumerate(audit) if r['seed']==seed]
            grouped[seed]=dict(n=len(ids),hit=int(hit[ids].sum()),delta=int(hit[ids].sum()-ref[ids].sum()))
        deltas=np.array([[v['delta'],v['n']] for v in grouped.values()])
        sample=deltas[np.random.default_rng(574).integers(0,len(deltas),(20000,len(deltas)))].sum(1)
        ci=np.quantile(100*sample[:,0]/sample[:,1],[.025,.975]).round(2).tolist()
        stats.update(cards=cards,boss_hit=int(hit[boss].sum()),boss_n=len(boss),
            gains=int((hit&~ref).sum()),losses=int((~hit&ref).sum()),seed_bootstrap_pp=ci)
        print(key,stats,flush=True)
        report[key]=dict(stats=stats,by_seed=grouped)
        write(LAB/'test.json',report)
    return report

@torch.inference_mode()
def speed():
    setup()
    from sts2_combat_grpo import vision
    base=teacher()
    paths=[DATA/r['image'] for r in read('val')[::6]]
    embed=vision()
    def inputs(path):
        with Image.open(path) as im:return torch.from_numpy(small(im))[None].cuda(),None
    results={}
    choices=locked()['choices']
    models=[build_net(base,k) for k in choices]
    timings={k:[] for k in choices}
    # Interleave on identical PNGs, synchronize around complete single-frame inference.
    for i,path in enumerate(paths[:6]+paths):
        for j in range(len(models)):
            key=choices[(i+j)%len(models)]
            model=models[(i+j)%len(models)]
            prepare=embed if 'qwen' in key else inputs
            torch.cuda.synchronize()
            start=time.perf_counter()
            x,q=prepare(path)
            pred=steady_click(model.sample(x,q)[0].cpu().numpy())
            decode(pred,(0,0,1920,1080))
            torch.cuda.synchronize()
            if i>=6:timings[key].append((time.perf_counter()-start)*1000)
    for key,t in timings.items():
        results[key]=dict(n=len(t),median_ms=round(float(np.median(t)),2),p90_ms=round(float(np.quantile(t,.9)),2))
    write(LAB/'latency.json',results)
    print(results,flush=True)

if __name__=='__main__':
    import sys
    task=sys.argv[1]
    if task=='compare':compare(['qwen',*sys.argv[2:]])
    elif task=='lock':lock()
    elif task=='test':test()
    elif task=='speed':speed()
    else:raise ValueError(task)
