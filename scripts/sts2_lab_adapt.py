"""Timing and transfer of lightweight candidate adapters on completed games, without Qwen."""
import json,time,math
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image
import numpy as np
from sts2_lab_temporal import (load,LAB,DATA,setup,read,small,features,inputs,matches,save,write,
                                StreamPolicy,integrate,steady_click,decode)
from sts2_replay_fit import labels,EXTRA
from sts2_selfplay_loop import OUT,PILOTS
from sts2_unified import endpoints

from sts2_lab_residual import Residual

@torch.no_grad()
def pairs(policy,games):
    corpus=list(map(json.loads,EXTRA.read_bytes().splitlines()))
    features_list=[]
    counts=[]
    for g in games:
        batch=PILOTS/g['batch']
        seed=g['seed']
        rows=labels(seed,[batch],[r for r in corpus if r['seed']==seed])
        rows=[r for r in rows if r['kind'] in ('map','map_transfer','combat')]
        if not rows:continue
        pieces=[]
        for i in range(0,len(rows),24):
            chunk=rows[i:i+24]
            xs=[]
            for row in chunk:
                with Image.open(DATA/row['image']) as im:xs.append(small(im))
            x=torch.tensor(np.stack(xs),device='cuda')
            h,local,xy,raw,prior=features(policy.base,policy.risk,x)
            # Hand and map examples are isolated. Do not infer a predecessor across gaps.
            prior=prior+F.softplus(policy.change(h,torch.zeros_like(h),local,xy))
            y=torch.tensor([r['action'] for r in chunk],device='cuda')
            pieces.append((h,local,xy,prior,y))
        features_list.append([torch.cat(a) for a in zip(*pieces)])
        counts.append(dict(seed=seed,batch=g['batch'],n=len(rows),combat=sum(r['kind']=='combat' for r in rows)))
    return [torch.cat(a) for a in zip(*features_list)],counts

@torch.no_grad()
def from_cache(policy,name):
    h,last,local,xy,raw,prior,y,event,revisited=inputs(policy.base,policy.risk,name)
    prior=prior+F.softplus(policy.change(h,last,local,xy))
    return [h,local,xy,prior,y]

@torch.no_grad()
def metrics(net,ds):
    h,local,xy,prior,y=ds
    top=(prior+net(h,local,xy)).argmax(1)
    ok=matches(xy,y)
    return dict(n=len(h),hit=int(ok[torch.arange(len(h)),top].sum()),
            attainable=int(ok.any(1).sum()),changes=int((top!=prior.argmax(1)).sum()))

def update(method,tr,ref,seed):
    torch.manual_seed(seed)
    h,local,xy,prior,y=tr
    hit=matches(xy,y)
    ok=hit.any(1)
    target=hit.float()/hit.sum(1,keepdim=True).clamp_min(1)
    net=Residual().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.02)
    torch.cuda.synchronize()
    t=time.perf_counter()
    for j in range(96):
        out=net(h,local,xy)
        loss=F.cross_entropy((prior+out)[ok],target[ok])
        if method=='mixed':
            ids=torch.randint(len(ref[0]),(96,),device='cuda')
            a,b,c,d,e=[r[ids] for r in ref]
            shift=net(a,b,c)
            replay=matches(c,e).float()
            replay=replay/replay.sum(-1,keepdim=True).clamp_min(1)
            loss=loss+F.cross_entropy(d+shift,replay)+4*F.kl_div((d+shift).log_softmax(-1),d.softmax(-1),reduction='batchmean')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    torch.cuda.synchronize()
    return net.eval(),round((time.perf_counter()-t)*1000,1)

def run():
    setup()
    policy=load(LAB/'temporal.student.pt')
    games=json.loads((OUT/'continuous-v1/journal.json').read_bytes())['owned']
    old=[]
    future=[]
    for seed in sorted({g['seed'] for g in games}):
        seq=sorted([g for g in games if g['seed']==seed and not g['success']],key=lambda g:g['batch'])
        if len(seq)>=2:old.extend(seq[:-1]);future.append(seq[-1])
    if not old or not future:raise ValueError('Need two consecutive games')
    t=time.perf_counter()
    tr,src=pairs(policy,old)
    elapsed=time.perf_counter()-t
    te,tgt=pairs(policy,future)
    ref=from_cache(policy,'train')
    val=from_cache(policy,'val')
    print('sources',src,'later',tgt,flush=True)
    def score(net):return {n:metrics(net,ds) for n,ds in [('fit',tr),('later',te),('val',val)]}
    report=dict(train=src,later=tgt,encoding_seconds=round(elapsed,2),
        original=score(Residual().cuda()),trials=[])
    print('before',report['original'],flush=True)
    best=None
    winner=None
    for seed in (42,73,137):
        for method in ('direct','mixed'):
            net,ms=update(method,tr,ref,seed)
            row=dict(mode=method,seed=seed,update_ms=ms,params=sum(p.numel() for p in net.parameters()),**score(net))
            print(row,flush=True)
            report['trials'].append(row)
            # Historical later games are diagnostic only. Select by general validation and training support.
            if method=='mixed' and row['val']['hit']>=report['original']['val']['hit'] and row['fit']['hit']>report['original']['fit']['hit']:
                rank=row['val']['hit'],row['fit']['hit'],-row['val']['changes']
                if best is None or rank>best:
                    best=rank
                    winner=net
                    report['selected_seed']=seed
    if winner is not None:
        pack=torch.load(LAB/'temporal.student.pt',map_location='cpu',weights_only=True)
        pack['adapter']=winner.state_dict()
        pack['key']='temporal-mixed'
        dest=LAB/'adapted.student.pt'
        temp=dest.with_suffix('.tmp')
        torch.save(pack,temp)
        load(temp)
        temp.replace(dest)
        report['selected_sha256']=__import__('hashlib').sha256(dest.read_bytes()).hexdigest()
    write(LAB/'adapt.json',report)
if __name__=='__main__':run()
