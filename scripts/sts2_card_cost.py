"""Estimate net energy spent from existing visual tokens. No live weight writes."""
import json,time,os
from concurrent.futures import ThreadPoolExecutor
import torch
from torch import nn
from torch.nn import functional as F
from sts2_lab import Tiny,split,fuse,LAB,sha
from sts2_turn_data import ROOT,cases,image,split as partition
from sts2_online_env import OUT,write


def transitions():
    meta={}
    for t in map(json.loads,(ROOT/'turns.jsonl').read_bytes().splitlines()):
        for s in t['steps']:
            if s['action']=='end' or not s['progress']:continue
            a,b=s['before'],s['after']
            meta[s['image']]=[a['energy']-b['energy'],len(b['hand'])-len(a['hand'])]
    for r in cases():
        yield dict(**r,stats=meta[r['path']])


@torch.inference_mode()
def extract():
    cfg=json.loads((LAB/'switch.policy.json').read_bytes())
    path=LAB/cfg['cheap']
    if sha(path)!=cfg['cheap_sha']:raise ValueError('Changed visual weights')
    manifest=(cfg['cheap_sha'],sha(ROOT/'turns.jsonl'))
    dest=OUT/'card-tokens.pt'
    if dest.exists():
        saved=torch.load(dest,weights_only=True,map_location='cpu')
        if saved['manifest']==manifest:return saved
    net=Tiny(None,device='cpu')
    net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu')['model'])
    data=list(transitions())
    feats=[]
    start=time.monotonic()
    with ThreadPoolExecutor(2) as pool:
        for i in range(0,len(data),12):
            rows=data[i:i+12]
            x=torch.stack(list(pool.map(image,[r['path'] for r in rows])))
            xy=torch.tensor([r['xy'] for r in rows])
            _,f,_=fuse(net,*split(net,x,None))
            t=F.grid_sample(f,xy.view(-1,1,2,2)*2-1,align_corners=False)
            feats.append(F.layer_norm(t.transpose(1,3).reshape(len(rows),96),(96,)))
            if i%480==0:print('tokens',i,len(data),round(time.monotonic()-start,1),flush=True)
    saved=dict(manifest=manifest,features=torch.cat(feats),stats=torch.tensor([r['stats'] for r in data]),
               seeds=[r['seed'] for r in data])
    tmp=dest.with_suffix('.tmp')
    torch.save(saved,tmp)
    os.replace(tmp,dest)
    return saved


def metrics(z,y):
    p=z.softmax(-1)
    pred=p.argmax(1)
    correct=pred==y
    recall=[float(correct[y==i].float().mean()) if (y==i).any() else None for i in range(3)]
    return dict(n=len(y),counts=y.bincount(minlength=3).tolist(),accuracy=float(correct.float().mean()),
                nll=float(F.cross_entropy(z,y)),recall=recall,
                confident=int((p.amax(1)>.9).sum()),errors=int(((p.amax(1)>.9)&~correct).sum()))


def network(mode):
    n=96 if mode=='joint' else 48
    net=nn.Linear(n,3) if mode=='linear' else nn.Sequential(
        nn.Linear(n,64),nn.SiLU(),nn.Dropout(.12),nn.Linear(64,3))
    return net,n


def fit(x,y,train,val,mode):
    torch.manual_seed(591)
    net,n=network(mode)
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    best=float('inf')
    for epoch in range(40):
        net.train()
        for i in train[torch.randperm(len(train))].split(128):
            z=net(x[i,:n])
            loss=F.cross_entropy(z,y[i])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            score=float(F.cross_entropy(net(x[val,:n]),y[val]))
        if score<best:
            best=score
            saved={k:v.clone() for k,v in net.state_dict().items()}
            selected=epoch+1
    net.load_state_dict(saved)
    return net.eval().requires_grad_(False),selected,n


def live():
    from sts2_main_effects import cached
    from sts2_grpo_ablation import groups
    from sts2_visual_effects import examples
    rows=examples(cached())+examples(groups())
    seen=set()
    for r in rows:
        key=(r['seed'],r['key'],r['after'])
        if r['spent'] is None or key in seen:continue
        seen.add(key)
        yield r


def load_cost():
    path=OUT/'card-cost.pt'
    if not path.is_file():return None
    saved=torch.load(path,weights_only=True,map_location='cpu')
    if saved['config']!=sha(LAB/'switch.policy.json'):return None
    with torch.random.fork_rng(devices=[]):
        net,n=network(saved['mode'])
        net.load_state_dict(saved['weights'])
    net.eval().requires_grad_(False)
    return lambda f:net(f[...,:n]).softmax(-1)


def affordable(probs,a,b,spent,confidence=.9):
    # Class 2 also contains cards costing more than two. Don't assume an
    # unknown high-cost alternative fits the budget of an observed 2-cost play.
    if spent not in (1,2) or not torch.isfinite(probs).all():return False
    return bool(probs[a,spent]>=confidence and probs[b,:2].sum()>=confidence)


def experiment():
    d=extract()
    x=d['features'].clone()
    y=d['stats'][:,0].clamp(0,2).clone()
    tr,va,te=[torch.tensor([i for i,s in enumerate(d['seeds']) if partition(s)==part])
              for part in ('train','val','test')]
    online=[r for r in live() if r['seed'] not in set(d['seeds'])]
    report={}
    candidates={}
    for mode in ('linear','source','joint'):
        model,epoch,n=fit(x,y,tr,va,mode)
        candidates[mode]=model.state_dict()
        result=dict(epoch=epoch,train=len(tr),val=metrics(model(x[va,:n]),y[va]),
                    test=metrics(model(x[te,:n]),y[te]))
        if online:
            inputs=torch.stack([r['f'][0,r['idx'],:n] for r in online])
            target=torch.tensor([r['spent'] for r in online]).clamp(0,2)
            result['online']=metrics(model(inputs),target)
        report[mode]=result
        print(mode,result,flush=True)
    chosen=min(report,key=lambda m:report[m]['val']['nll'])
    write(OUT/'card-cost.json',dict(chosen=chosen,results=report))
    tmp=OUT/'card-cost.tmp'
    torch.save(dict(mode=chosen,weights=candidates[chosen],config=sha(LAB/'switch.policy.json')),tmp)
    os.replace(tmp,OUT/'card-cost.pt')


if __name__=='__main__':
    torch.set_num_threads(2)
    experiment()
