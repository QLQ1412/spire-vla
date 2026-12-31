"""Matched training of frozen Qwen3.5-2B and 4B visual backbones."""
import json,time,hashlib
from pathlib import Path
import torch
import torch.nn.functional as F
from sts2_qwen4b_probe import BASE,OUT,encode_rows
from sts2_unified_cache import read
from sts2_unified import Shared,selected,measure

TRAIN=[r for r in map(json.loads,(BASE/'outputs/sts2-unified/expansion/train.jsonl').read_bytes().splitlines())
       if r['seed']=='2A2799E7DB2']
VAL=read('val')
assert len(TRAIN)==290 and len(VAL)==514
EPOCHS=50
BATCH=24
LR=.0009

def features(name):
    model=BASE/'models'/('Qwen3.5-'+name)
    dim=2048 if name=='2B' else 2560
    a=encode_rows(TRAIN,'train-'+name,model,dim)
    b=encode_rows(VAL,'val-'+name,model,dim)
    key='projection-'+name+'.pt'
    path=OUT/key
    if path.exists():
        proj=torch.load(path,weights_only=True,map_location='cuda')
    else:
        q=F.normalize(a['q'].cuda().float().reshape(-1,dim),dim=-1)
        mean=q.mean(0)
        torch.manual_seed(73)
        _,singular,basis=torch.pca_lowrank(q-mean,q=256,center=False,niter=2)
        proj=dict(mean=mean,matrix=basis/(singular.square()/len(q)).clamp_min(1e-8).sqrt())
        torch.save({k:v.cpu() for k,v in proj.items()},path)
    def ready(obj):
        x=obj['x'].cuda()
        q=F.normalize(obj['q'].cuda().float(),dim=-1)
        q=((q-proj['mean'])@proj['matrix']).clamp(-8,8).half()
        return x,q,obj['y'].cuda()
    return ready(a),ready(b)

def run(name,pretrained=False):
    torch.cuda.empty_cache()
    tr,va=features(name)
    torch.manual_seed(42)
    if pretrained:
        net=selected('supervised').eval().requires_grad_(False)
        for module in (net.down,net.release,net.query,net.modulate,net.relational,net.fuse,net.fine,net.global_pool):
            module.requires_grad_(True)
        opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=.00012)
    else:
        net=Shared('supervised').cuda()
        net.fit_geometry(tr[2])
        opt=torch.optim.AdamW(net.parameters(),lr=LR,weight_decay=.008)
    prefix='transfer-' if pretrained else 'matched-'
    history=[]
    t=time.monotonic()
    for ep in range(EPOCHS+1):
        if ep:
            for idx in torch.randperm(len(tr[0]),device='cuda').split(BATCH):
                opt.zero_grad(set_to_none=True)
                if pretrained:
                    loss,_=net.loss(*(v[idx] for v in tr))
                else:
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        loss,_=net.loss(*(v[idx] for v in tr))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1. if pretrained else 2.,error_if_nonfinite=True)
                opt.step()
        if ep%5:continue
        train_score,val_score=measure(net,tr)[0],measure(net,va)[0]
        row=dict(epoch=ep,train=train_score,val=val_score)
        history.append(row)
        print(prefix+name,ep,train_score['hit'],val_score['hit'],val_score['rejected'],
              'seconds',round(time.monotonic()-t),flush=True)
        (OUT/(prefix+name+'.json')).write_text(json.dumps(dict(config=dict(
            train=len(TRAIN),val=len(VAL),epochs=EPOCHS,batch=BATCH,lr=.00012 if pretrained else LR,seed=42,
            vision='frozen',pca=256),history=history),indent=2))
    torch.save(net.state_dict(),OUT/(prefix+name+'.pt'))

if __name__=='__main__':
    torch.set_num_threads(3)
    import sys
    for name in ['2B','4B']:run(name,'--transfer' in sys.argv)
