"""Fit a drag policy with verified draw-card transitions. Keep the original split intact."""
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,os,time
import numpy as np
import torch
from sts2_ground_cache import DATA,BASE,rows_for,crop,atomic,key
from sts2_grounded import labels
from sts2_hand_attention import Attentive,data,validation_data,selected as baseline
from sts2_enemy import selected as enemy_head
from sts2_mouse_infer import decode,steady_click
from sts2_draw_build import WORK
from sts2_distill import distributions
from sts2_flow_eval import seeds


def extra(name):
    rows=list(map(json.loads,(WORK/f'{name}.jsonl').read_bytes().splitlines()))
    if not seeds(rows)<=seeds(rows_for(name)):raise ValueError('Split mismatch')
    file=WORK/(name+'-'+key(rows)[:16]+'.pt')
    if not file.exists():
        with ThreadPoolExecutor(3) as pool:
            x=np.stack(list(pool.map(crop,[DATA/r['image'] for r in rows])))
        torch.save(torch.from_numpy(x),file.with_suffix('.tmp'))
        os.replace(file.with_suffix('.tmp'),file)
    return rows,torch.load(file,weights_only=True,map_location='cpu').cuda()


def training():
    x,d=data()
    orig=rows_for('train')+rows_for('finish')
    added,z=extra('train')
    info=WORK/'targets.pt'
    rows=orig+added
    if not info.exists():
        torch.save(dict(labels=labels(rows),version=key(rows)),WORK/'targets.tmp')
        os.replace(WORK/'targets.tmp',info)
    state=torch.load(info,weights_only=True,map_location='cpu')
    assert state['version']==key(rows)
    y=state['labels']
    assert torch.equal(y['ids'][:len(x)],d['ids'])
    assert len(y['ids'])==len(x)+len(z)
    old=torch.load(BASE/'distill/soft.pt',weights_only=True,map_location='cpu')
    assert old['version']==key([orig[i] for i in d['ids'].tolist()])
    y['distribution']=torch.cat([old['d'],distributions(added)])
    return torch.cat([x,z]),y


def test_data(name):
    rows,x,mask,prev=validation_data(name)
    ex,z=extra(name)
    return rows+ex,torch.cat([x,z]),np.concatenate([mask,np.ones(len(ex),bool)]),prev,len(ex)


def measure(model,enemy,d):
    rows,x,mask,prev,n=d
    model.eval()
    pred=np.zeros((len(rows),32,4))
    pred[:len(prev)]=prev
    pred[mask]=torch.cat([model.sample(a,enemy=enemy) for a in x.split(48)]).cpu().numpy()
    pred=np.stack([steady_click(a) for a in pred])
    truth=np.array([r['action'] for r in rows])
    def xy(a):
        down=a[np.arange(len(a)),(a[:,:,2]>.5).argmax(1),:2]
        return np.stack([down,a[:,-1,:2]],1)*[1920,1080]
    ref=xy(truth)
    active=np.linalg.norm(ref[:,0]-ref[:,1],axis=1)>200
    dist=np.linalg.norm(xy(pred)-ref,axis=2).max(1)
    hit=dist<=64
    original=active.copy()
    original[-n:]=False
    rejected=sum('rejected' in decode(a,[0,0,1920,1080]) for a in pred)
    metrics=dict(base=int(hit[original].sum()),base_n=int(original.sum()),draw=int(hit[-n:].sum()),draw_n=n,
                 combined=int(hit[active].sum()),combined_n=int(active.sum()),rejects=rejected)
    metrics['score']=metrics['combined']-len(rows)*rejected
    return metrics,pred


def train(hard=False):
    torch.manual_seed(42 if hard else 93)
    folder=WORK/'hard' if hard else WORK
    folder.mkdir(exist_ok=True)
    x,d=training()
    val=test_data('val')
    net=Attentive().cuda()
    for k in ('loc','centers','play','basis'):getattr(net,k).copy_(d[k])
    enemy=enemy_head()
    opt=torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.008)
    values={k:d[k].cuda() for k in ('counts','selected','kind','card','enemy','board','y','distribution')}
    if hard:values.pop('distribution')
    history={0:measure(baseline(),enemy,val)[0]}
    print('baseline val',history[0],flush=True)
    for ep in range(1,11 if hard else 13):
        ck=folder/f'epoch-{ep}.pt'
        if ck.exists():
            st=torch.load(ck,map_location='cpu',weights_only=True)
            net.load_state_dict(st['model'])
            opt.load_state_dict(st['optimizer'])
            torch.cuda.set_rng_state(st['rng'])
            history[ep]=st['stats']
            continue
        start=time.monotonic()
        net.train()
        losses=[]
        for g in opt.param_groups:g['lr']=.0008 if ep<=6 else (.0003 if ep<=10 else .0001)
        for idx in torch.randperm(len(x),device='cuda').split(48):
            opt.zero_grad(set_to_none=True)
            loss=net.loss(x[idx],{k:v[idx] for k,v in values.items()})
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        v,_=measure(net,enemy,val)
        v['loss']=float(np.mean(losses))
        history[ep]=v
        print(ep,round(time.monotonic()-start,1),v['base'],v['draw'],v['combined'],flush=True)
        torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),rng=torch.cuda.get_rng_state(),stats=v),folder/'epoch.tmp')
        os.replace(folder/'epoch.tmp',ck)
        atomic(folder/'progress.json',json.dumps(history,indent=2))
    best=max([i for i in history if i],key=lambda i:(history[i]['score'],history[i]['base']))
    sha=hashlib.sha256((folder/f'epoch-{best}.pt').read_bytes()).hexdigest()
    atomic(folder/'selection.json',json.dumps(dict(epoch=best,sha256=sha,history=history),indent=2))
    print('selected candidate',best,flush=True)


def selected(hard=False):
    folder=WORK/'hard' if hard else WORK
    cfg=json.loads((folder/'selection.json').read_bytes())
    ck=folder/f"epoch-{cfg['epoch']}.pt"
    if hashlib.sha256(ck.read_bytes()).hexdigest()!=cfg['sha256']:raise ValueError('checkpoint mismatch')
    m=Attentive()
    m.load_state_dict(torch.load(ck,weights_only=True,map_location='cpu')['model'])
    return m.cuda().eval()


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--hard',action='store_true')
    hard=parser.parse_args().hard
    torch.set_num_threads(2)
    train(hard)
    folder=WORK/'hard' if hard else WORK
    test=test_data('test')
    enemy=enemy_head()
    stats={}
    for k,model in [('baseline',baseline()),('candidate',selected(hard))]:
        stats[k],pred=measure(model,enemy,test)
        print(k,stats[k],flush=True)
        atomic(folder/f'pred-{k}.jsonl',''.join(json.dumps(dict(image=r['image'],action=a.tolist()),
               allow_nan=False)+'\n' for r,a in zip(test[0],pred,strict=True)))
    atomic(folder/'eval-test.json',json.dumps(stats,indent=2))
