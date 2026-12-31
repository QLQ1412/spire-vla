"""Train a screenshot-only candidate on newly encountered, teacher-labelled states."""
import argparse,json,hashlib,os
from pathlib import Path
import torch,numpy as np
from sts2_pure_fit import DATA,ROOT,SEED,pairs
from sts2_unified_cache import prepare,encoder,project,projection
from sts2_seed_fit import cached
from sts2_unified import selected,measure,data,atomic

def train(batch,start,out,replay_batches=(),seed=SEED):
    torch.manual_seed(42)
    torch.set_num_threads(3)
    names={batch.name,*[p.name for p in replay_batches]}
    rows=[r for r in pairs(seed) if r['image'].split('/')[1] in names]
    if not rows:raise ValueError('No verified expert alignment for failed states')
    out.mkdir(parents=True,exist_ok=True)
    atomic(out/'alignment.json',json.dumps(rows))
    cache=out/'features.pt'
    if not cache.exists():
        enc=encoder('cuda');proj=projection()
        parts=[]
        for j in range(0,len(rows),5):
            b=[prepare((r['image'],True)) for r in rows[j:j+5]]
            parts.append((torch.from_numpy(np.stack([x for x,_ in b])),
                          project(enc([x for _,x in b]),proj).half().cpu()))
        torch.save((torch.cat([a for a,_ in parts]),torch.cat([b for _,b in parts]),
                    torch.tensor([r['action'] for r in rows])),cache.with_suffix('.tmp'))
        os.replace(cache.with_suffix('.tmp'),cache)
        del enc
    recent=torch.load(cache,weights_only=True,map_location='cuda')
    reference=cached(seed)
    replay=data('train')
    val=data('val')
    net=selected('supervised').eval().requires_grad_(False)
    net.load_state_dict(torch.load(start,weights_only=True,map_location='cpu'))
    before=measure(net,recent)[0],measure(net,val)[0]
    for m in [net.down,net.release,net.query,net.modulate,net.relational,net.fuse,net.fine,net.global_pool]:
        m.requires_grad_(True)
    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=.000065)
    best=(-1,None)
    logs=[]
    for epoch in range(21):
        if epoch:
            for idx in torch.randperm(len(recent[0]),device='cuda').split(16):
                a=torch.randint(len(reference[0]),(12,),device='cuda')
                b=torch.randint(len(replay[0]),(8,),device='cuda')
                opt.zero_grad(set_to_none=True)
                loss,_=net.loss(*(torch.cat([u[idx],v[a],w[b]]) for u,v,w in zip(recent,reference,replay)))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
        if epoch%4:continue
        current=measure(net,recent)[0],measure(net,val)[0]
        logs.append(dict(epoch=epoch,recent=current[0],val=current[1]))
        score=current[0]['hit']+.3*current[1]['hit']
        print('epoch',epoch,'recent',current[0]['hit'],'val',current[1]['hit'],flush=True)
        if (current[0]['hit']>before[0]['hit'] and
            current[1]['hit']>=before[1]['hit']-3 and
            not any(s['rejected'] for s in current) and score>best[0]):
            best=score,epoch
            torch.save(net.state_dict(),out/'candidate.tmp')
            os.replace(out/'candidate.tmp',out/'candidate.pt')
    report=dict(batch=batch.name,seed=seed,replay_batches=sorted(names-{batch.name}),start=str(start),start_sha256=hashlib.sha256(start.read_bytes()).hexdigest(),
                aligned=len(rows),before=dict(recent=before[0],val=before[1]),epochs=logs,
                selected=best[1])
    atomic(out/'result.json',json.dumps(report,indent=2))
    return out/'candidate.pt' if best[1] is not None else None

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--batch',type=Path,required=True)
    p.add_argument('--seed',default=SEED)
    p.add_argument('--replay-batch',type=Path,action='append',default=[])
    p.add_argument('--start',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    print(train(a.batch,a.start,a.out,a.replay_batch,a.seed),flush=True)
