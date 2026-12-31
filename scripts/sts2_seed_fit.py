"""Fine-tune one shared screenshot policy on audited training-seed demonstrations."""
import json,hashlib,os,copy
import torch
import numpy as np
from sts2_unified import ROOT,Shared,selected,atomic,measure,small,data,read
from sts2_unified_cache import prepare,project,projection,DATA,encoder
from sts2_mouse_infer import decode
from sts2_spatial_flow import norm
from pathlib import Path

OUT=ROOT/'seed-fit'
OUT.mkdir(exist_ok=True)
SEED='2A2799E7DB2'


def cached(seed=SEED):
    rows=[r for r in map(json.loads,(ROOT/'expansion/train.jsonl').read_bytes().splitlines()) if r['seed']==seed]
    if not rows:raise ValueError(f'No expert demonstrations for seed {seed}')
    digest=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
    file=OUT/(digest+'.pt')
    if not file.exists():
        proj=projection()
        embed=encoder('cuda')
        xs=[];qs=[]
        for i in range(0,len(rows),6):
            chunk=rows[i:i+6]
            for r in chunk:
                assert hashlib.sha256((DATA/r['image']).read_bytes()).hexdigest()==r['sha256']
                assert 'rejected' not in decode(r['action'],(0,0,1920,1080))
            pairs=[prepare((r['image'],True)) for r in chunk]
            xs.append(torch.from_numpy(np.stack([x for x,_ in pairs])))
            qs.append(project(embed([q for _,q in pairs]),proj).half().cpu())
            if i%60==0:print(i,flush=True)
        torch.save([torch.cat(xs),torch.cat(qs),torch.tensor([r['action'] for r in rows])],file.with_suffix('.tmp'))
        os.replace(file.with_suffix('.tmp'),file)
    return torch.load(file,weights_only=True,map_location='cuda')


def fit():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    x,q,y=cached()
    val=data('val')
    net=selected('supervised')
    net.correct.requires_grad_(False)
    net.identity.requires_grad_(False)
    net.eval()
    net.requires_grad_(False)
    for module in (net.down,net.release,net.query,net.modulate,net.relational,net.fuse,net.fine,net.global_pool):
        module.requires_grad_(True)
    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=.00012)
    records=[]
    best=-1e6
    for epoch in range(51):
        if epoch:
            for idx in torch.randperm(len(x),device='cuda').split(24):
                opt.zero_grad(set_to_none=True)
                loss,_=net.loss(x[idx],q[idx],y[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
        if epoch%5:continue
        a,_=measure(net,(x,q,y))
        b,_=measure(net,val)
        score=a['score']+.45*b['score']
        print(epoch,a['hit'],b['hit'],a['rejected'],b['rejected'],flush=True)
        records.append(dict(epoch=epoch,train=a,val=b,score=score))
        if score>best and not a['rejected'] and not b['rejected'] and b['click_hit']>=200:
            best=score
            torch.save(net.state_dict(),OUT/'model.tmp')
            os.replace(OUT/'model.tmp',OUT/'model.pt')
            atomic(OUT/'selected.json',json.dumps(records[-1],indent=2))
        atomic(OUT/'history.json',json.dumps(records,indent=2))


if __name__=='__main__':fit()
