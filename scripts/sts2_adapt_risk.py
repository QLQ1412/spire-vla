"""Chronological self-play adaptation. Keep future games out of model selection."""
import json,copy,statistics,time
import numpy as np
import torch
from torch.nn import functional as F
from sts2_online_env import OUT,write
from sts2_online_grpo import seed_for
from sts2_risk_select import load,predict,metrics,TRIALS
from sts2_threat import loss_fn


def partition(run):
    if 5<=run<15:return 'train'
    if 15<=run<20:return 'val'
    if 20<=run<25:return 'test'


def data(device):
    order={seed_for(i):i for i in range(5,25)}
    blocks={k:[] for k in ('train','val','test')}
    for path in sorted((OUT/'turns').glob('*.npz')):
        with np.load(path,allow_pickle=False) as f:
            r=json.loads(str(f['info']))
            run=order.get(r.get('seed'))
            if run is None:continue
            block=blocks[partition(run)]
            block.append((run,f['image'],r['xy'],[r['after'],r['block'],max(0,r['after']-r['block']),
                r['loss'],int(r['stable'])]))
    out={}
    for name,rows in blocks.items():
        if not rows:raise ValueError('Missing chronological split '+name)
        run,im,xy,stats=zip(*rows)
        out[name]=(torch.tensor(run,device=device),torch.as_tensor(np.stack(im),device=device),
                   torch.tensor(xy,dtype=torch.float32,device=device),torch.tensor(stats,device=device))
    return out


def score(estimate,block):
    run,_,_,stats=block
    y=stats[:,3]
    result=metrics(estimate,y)
    by={}
    for r in run.unique().tolist():
        mask=run==r
        row=metrics(estimate[mask],y[mask])
        by[str(r)]=row['bce']+.15*row['mae']
    return dict(result,per_run=by,cost=statistics.mean(by.values()))


def adapt(name,mode,tr,val,device):
    torch.manual_seed(int(name.rsplit('-',1)[-1]))
    model=load(name,device)
    # Small correlated batches must not rewrite frozen batch-normalization statistics.
    model.eval().requires_grad_(False)
    if mode=='readout':
        for part in (model.enemy,model.shield,model.card):part.out.requires_grad_(True)
    elif mode=='scene':
        model.enemy.requires_grad_(True)
        model.shield.requires_grad_(True)
    else:raise ValueError(mode)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                          lr=.00035 if mode=='readout' else .00007)
    runs,x,xy,stats=tr
    y=stats[:,3].float()
    best=None
    # Each seed contributes equal expected mass regardless of how many retries it had.
    weights=runs.bincount()[runs].float().reciprocal()
    weights/=weights.mean()
    for epoch in range(12):
        for i in torch.randperm(len(x),device=device).split(48):
            out=model(x[i],xy[i,None])
            prob,hp=model.estimate(out)
            bce=F.binary_cross_entropy(prob[:,0].clamp(.001,.999),(y[i]>0).float(),reduction='none')
            mae=F.smooth_l1_loss(hp[:,0],y[i],reduction='none')
            # Use stable enemy transitions for the decomposed threat targets.
            yes=torch.ones(len(i),device=device,dtype=torch.bool)
            loss=(weights[i]*(bce+.15*mae)).mean()+.15*loss_fn(out,stats[i],yes,yes)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        cost=score(predict(model,val[1],val[2]),val)['cost']
        if best is None or cost<best[0]:
            best=(cost,epoch+1,copy.deepcopy(model.state_dict()))
    model.load_state_dict(best[2])
    return model,best[1]


def main():
    torch.set_num_threads(2)
    start=time.monotonic()
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda':torch.cuda.set_per_process_memory_fraction(.18)
    blocks=data(device)
    names=json.loads((TRIALS/'selection.json').read_bytes())['members']
    report=dict(n={k:len(z[0]) for k,z in blocks.items()},members=names,methods={})
    print(report['n'],flush=True)
    models={}
    for mode in ('frozen','readout','scene'):
        nets=[]
        epochs=[]
        for name in names:
            if mode=='frozen':net,epoch=load(name,device),0
            else:net,epoch=adapt(name,mode,blocks['train'],blocks['val'],device)
            epochs.append(epoch)
            nets.append(net)
        models[mode]=nets
        def assess(block):
            return score(torch.stack([predict(m,block[1],block[2]) for m in nets]).mean(0),block)
        report['methods'][mode]=dict(epochs=epochs,val=assess(blocks['val']))
        print(mode,'val',report['methods'][mode]['val']['cost'],flush=True)
    selected=min(models,key=lambda k:report['methods'][k]['val']['cost'])
    report['selected_by_val']=selected
    test=blocks['test']
    for mode,nets in models.items():
        result=score(torch.stack([predict(m,test[1],test[2]) for m in nets]).mean(0),test)
        report['methods'][mode]['test']=result
        print(mode,'test',result,flush=True)
    if selected!='frozen':
        torch.save(dict(members=names,models=[m.state_dict() for m in models[selected]]),OUT/'risk-challenger.pt')
    report['seconds']=time.monotonic()-start
    write(OUT/'adapt-risk.json',report)


if __name__=='__main__':main()
