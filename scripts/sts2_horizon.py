"""Offline visual action values. Score both the current turn and the entire fight.

Only the RGB observation and normalized drag go into the network. Historical
battle IDs, labels and exact observable matches are for training/evaluation only.
"""
import copy,json,time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from statistics import mean
import torch
from torch.nn import functional as F
from sts2_turn_net import Effects
from sts2_turn_data import split,image,ROOT,cases
from sts2_online_env import OUT,write
from sts2_risk_select import TRIALS,load


@torch.no_grad()
def shadow(trace,patch,proposal):
    """Freeze pre-intervention scores without changing selection or the RNG."""
    from sts2_visual_margin import distance
    paths=[OUT/f'horizon-{seed}.pt' for seed in (591,937,403)]
    if not all(p.is_file() for p in paths) or not (TRIALS/'selection.json').is_file():return None
    (_,f,p,_,idx),_,_,x=trace.records[proposal['frame']-1]
    if x is None:return None
    i=int(idx)
    j=int(distance(f[0],patch[2][0]).argmin())
    if i==j or p[0,j]<=-100 or distance(f[0,j],patch[2][0])>14:return None
    xy=(f[:,[i,j],-4:]+1)/2
    with torch.random.fork_rng(devices=[]):
        net=Effects('joint').eval()
        pred=[]
        for path in paths:
            net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            pred.append(net(x,xy)[0])
        value=torch.stack(pred).mean(0)
        danger=proposal.get('expected_savings')
        if danger is None:
            danger=[]
            for name in json.loads((TRIALS/'selection.json').read_bytes())['members']:
                head=load(name,'cpu')
                hp=head.estimate(head(x,xy))[1][0]
                danger.append(float(hp[0]-hp[1]))
    diff=value[0]-value[1]
    scores=dict(risk=mean(danger),turn=float(8*diff[4]),battle=float(16*diff[5]),
                combined=mean(danger)+float(16*diff[6]))
    return scores if all(torch.isfinite(torch.tensor(list(scores.values())))) else None


def dataset():
    valid={r['path'] for r in cases()}
    battles=defaultdict(list)
    for t in map(json.loads,(ROOT/'turns.jsonl').read_bytes().splitlines()):
        folder=t['steps'][0]['image'].replace('\\','/').rsplit('/',1)[0]
        battles[folder,t['floor']].append(t)
    for turns in battles.values():
        last=turns[-1]
        if not last['won'] or any(t['won'] for t in turns[:-1]):continue
        end=last['steps'][-1]['after']['hp']
        if not end or end<last['steps'][-1]['before']['hp']:continue
        for t in turns:
            if not t['closed']:continue
            for step in t['steps']:
                if step['image'] not in valid:continue
                a=step['before']
                key=(t['seed'],t['floor'],a['turn'],a['hp'],a['energy'],a['block'],
                     tuple(sorted(a['enemy'].items())),tuple(z[0] for z in a['hand']))
                net=a['hp']-end
                yield dict(key=key,split=split(t['seed']),xy=step['xy'],path=step['image'],
                    card=step['action'],end=end,loss=t['loss'],target=[
                        min(max(step['damage'],0),24)/12,min(max(step['shield'],0),16)/8,
                        float(step['damage']>0),float(step['shield']>0),
                        min(24,t['loss'])/8,net/16,(net-t['loss'])/16])


def prepare(rows,device):
    x=torch.empty((len(rows),216,384,3),dtype=torch.uint8)
    with ThreadPoolExecutor(4) as pool:
        for i,v in enumerate(pool.map(image,(r['path'] for r in rows))):x[i].copy_(v)
    return x.to(device),torch.tensor([r['xy'] for r in rows],device=device),torch.tensor(
        [r['target'] for r in rows],device=device)


def train(data,seed):
    torch.manual_seed(seed)
    x,p,y=data['train']
    model=Effects('joint').to(x.device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.02)
    best=None
    for epoch in range(16):
        if epoch==12:opt.param_groups[0]['lr']=.00035
        model.train()
        for i in torch.randperm(len(x),device=x.device).split(96):
            u,v=torch.randint(-2,3,(2,)).tolist()
            inp=x[i].roll((v,u),(1,2))
            xy=p[i]+p.new_tensor([u/384,v/216]*2)
            pred=model(inp,xy[:,None])[:,0]
            target=y[i]
            loss=F.smooth_l1_loss(pred,target,beta=.2,reduction='none')
            loss=loss[:,4:].mean()+.45*loss[:,:2].mean()+.18*F.binary_cross_entropy_with_logits(
                pred[:,2:4],target[:,2:4])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
            opt.step()
        model.eval()
        with torch.no_grad():
            val=metrics(model,data['val'])
            cost=val['battle_mae']+val['turn_mae']
            if best is None or cost<best[0]:best=(cost,epoch+1,copy.deepcopy(model.state_dict()))
    model.load_state_dict(best[2])
    return model,best[1]


@torch.no_grad()
def metrics(model,data):
    x,p,y=data
    pred=torch.cat([model(a,b[:,None])[:,0] for a,b in zip(x.split(64),p.split(64))])
    def mae(k,scale):return round(float((pred[:,k]-y[:,k]).abs().mean()*scale),3)
    return dict(n=len(y),turn_mae=mae(4,8),battle_mae=mae(5,16),damage_mae=mae(0,12),block_mae=mae(1,8))


def matched(rows):
    by=defaultdict(lambda:defaultdict(list))
    for i,r in enumerate(rows):by[r['key']][r['card']].append(i)
    for key,bucket in by.items():
        for a,b in combinations(bucket.values(),2):
            lo=min(rows[i]['end'] for i in a)-max(rows[i]['end'] for i in b)
            hi=min(rows[i]['end'] for i in b)-max(rows[i]['end'] for i in a)
            if max(lo,hi)<=0:continue
            yield (a,b,lo) if lo>0 else (b,a,hi)


@torch.no_grad()
def evaluate(models,risk,rows,data):
    im,p,_=data
    pairs=[]
    for a,b,gap in matched(rows):
        # Average over all recorded views for a state. One vote per decision.
        i,j=a[0],b[0]
        x=im[a+b]
        xy=p[[i,j]][None].expand(len(x),-1,-1)
        pred=torch.stack([m(x,xy) for m in models]).mean(0)
        danger=torch.stack([m.estimate(m(x,xy))[1] for m in risk]).mean(0)
        scores=dict(risk=danger,turn=8*pred[...,4],battle=16*pred[...,5],
                    combined=danger+16*pred[...,6])
        margins={k:round(float((val[:,1]-val[:,0]).mean()),4) for k,val in scores.items()}
        pairs.append(dict(seed=rows[i]['key'][0],floor=rows[i]['key'][1],turn=rows[i]['key'][2],
            net_gap=gap,margins=margins,immediate=mean(rows[t]['loss'] for t in b)-mean(rows[t]['loss'] for t in a)))
    summary={}
    for name in ('risk','turn','battle','combined'):
        summary[name]=dict(n=len(pairs),wins=sum(r['margins'][name]>0 for r in pairs),
            wrong=sum(r['margins'][name]<0 for r in pairs),
            strong=sum(r['net_gap']>=3 for r in pairs),
            strong_correct=sum(r['net_gap']>=3 and r['margins'][name]>0 for r in pairs))
    return dict(summary=summary,pairs=pairs)


def main():
    torch.set_num_threads(2)
    start=time.monotonic()
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda':torch.cuda.set_per_process_memory_fraction(.27)
    rows=defaultdict(list)
    for row in dataset():rows[row['split']].append(row)
    counts={k:len(v) for k,v in rows.items()}
    print('eligible drags from resolved fights',counts,flush=True)
    data={k:prepare(v,device) for k,v in rows.items()}
    models=[]
    report=dict(counts=counts,models=[],scope='successful historical combats only')
    for seed in (591,937,403):
        model,epoch=train(data,seed)
        models.append(model)
        info=dict(seed=seed,epoch=epoch,val=metrics(model,data['val']),test=metrics(model,data['test']))
        print(info,flush=True)
        report['models'].append(info)
        torch.save(model.state_dict(),OUT/f'horizon-{seed}.pt')
    risk=[load(n,device) for n in json.loads((TRIALS/'selection.json').read_bytes())['members']]
    for k in ('train','val','test'):
        report[k]=evaluate(models,risk,rows[k],data[k])
        print(k,report[k]['summary'],flush=True)
    report['seconds']=round(time.monotonic()-start,2)
    write(OUT/'horizon.json',report)


if __name__=='__main__':main()
