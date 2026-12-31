"""Fuse the Qwen visual token grid with hand-level attention before selecting a drag."""
import hashlib,json,os,time
import numpy as np
import torch
from torch import nn
from sts2_fusion_cache import DIR,load,projection,project
from sts2_ground_cache import BASE,rows_for,atomic
from sts2_hand_attention import Attentive,data,validation_data
from sts2_enemy import selected as enemy_head
from sts2_mouse_infer import decode,steady_click
from sts2_spatial_eval import scores


class Fusion(Attentive):
    def __init__(self):
        super().__init__()
        self.global_grid=nn.Sequential(
            nn.Dropout2d(.12),nn.Conv2d(256,64,1),nn.BatchNorm2d(64),nn.SiLU(),
            nn.Conv2d(64,48,3,padding=1),nn.BatchNorm2d(48),nn.SiLU(),
            nn.Conv2d(48,16,1),nn.Flatten(),nn.Linear(2880,128),nn.LayerNorm(128),nn.SiLU())
        self.mix=nn.Sequential(nn.Linear(256,128),nn.LayerNorm(128),nn.SiLU())

    def merge_world(self,world,features):
        global_view=self.global_grid(features.permute(0,3,1,2).float())
        return world+self.mix(torch.cat((world,global_view),1))


def train_data():
    x,d=data()
    rows=rows_for('train')
    ids=d['ids']
    q=torch.cat([load('train',rows,ids[ids<len(rows)]),
                 load('finish',rows_for('finish'),ids[ids>=len(rows)]-len(rows))])
    return x,q,d


def validation(name):
    rows,x,mask,_=validation_data(name)
    q=load(name,rows,torch.from_numpy(np.flatnonzero(mask)))
    ref=list(map(json.loads,(BASE/'focus'/f'pred-{name}.jsonl').read_bytes().splitlines()))
    if [r['image'] for r in ref]!=[r['image'] for r in rows]:raise ValueError('Image mismatch')
    return rows,x,q,mask,np.array([r['action'] for r in ref])


def evaluate(model,enemy,inputs):
    rows,x,q,mask,prev=inputs
    model.eval()
    pred=prev.copy()
    pred[mask]=torch.cat([model.sample((a,b),enemy=enemy) for a,b in zip(x.split(48),q.split(48),strict=True)]).cpu().numpy()
    pred=np.stack([steady_click(a) for a in pred])
    rejected=sum('rejected' in decode(a,[0,0,1920,1080]) for a in pred)
    m=scores(rows,pred)
    return dict(metrics=m,score=m['drag']['both_32px']+m['drag']['both_64px']-rejected,rejected=rejected),pred


def train(epochs=12):
    torch.manual_seed(42)
    x,q,d=train_data()
    val=validation('val')
    enemy=enemy_head()
    net=Fusion().cuda()
    for k in ('loc','centers','play','basis'):getattr(net,k).copy_(d[k])
    opt=torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.008)
    values={k:d[k].cuda() for k in ('counts','selected','kind','card','enemy','board','y')}
    history={}
    for ep in range(1,epochs+1):
        ck=DIR/f'epoch-{ep}.pt'
        if ck.exists():
            st=torch.load(ck,map_location='cpu',weights_only=True)
            net.load_state_dict(st['model'])
            opt.load_state_dict(st['optimizer'])
            torch.cuda.set_rng_state(st['rng'])
            history[ep]=st['stats']
            continue
        net.train()
        start=time.monotonic()
        losses=[]
        for g in opt.param_groups:g['lr']=.0008 if ep<=6 else (.0003 if ep<=10 else .0001)
        for idx in torch.randperm(len(x),device='cuda').split(48):
            opt.zero_grad(set_to_none=True)
            loss=net.loss((x[idx],q[idx]),{k:v[idx] for k,v in values.items()})
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        stats,_=evaluate(net,enemy,val)
        stats['loss']=float(np.mean(losses))
        history[ep]=stats
        print(ep,round(time.monotonic()-start,1),stats['loss'],stats['metrics']['drag']['both_64px'],flush=True)
        torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),rng=torch.cuda.get_rng_state(),
                        stats=stats),DIR/'epoch.tmp')
        os.replace(DIR/'epoch.tmp',ck)
        atomic(DIR/'progress.json',json.dumps(history,indent=2))
    best=max(history,key=lambda i:history[i]['score'])
    digest=hashlib.sha256((DIR/f'epoch-{best}.pt').read_bytes()).hexdigest()
    atomic(DIR/'selection.json',json.dumps(dict(epoch=best,sha256=digest)))
    print('selected',best)


def selected():
    cfg=json.loads((DIR/'selection.json').read_bytes())
    ck=DIR/f"epoch-{cfg['epoch']}.pt"
    if hashlib.sha256(ck.read_bytes()).hexdigest()!=cfg['sha256']:raise ValueError('checkpoint mismatch')
    m=Fusion()
    m.load_state_dict(torch.load(ck,weights_only=True,map_location='cpu')['model'])
    return m.cuda().eval()


if __name__=='__main__':
    torch.set_num_threads(2)
    train()
    for name in ['val','test']:
        inputs=validation(name)
        result,pred=evaluate(selected(),enemy_head(),inputs)
        print(name,result['metrics']['all']['both_64px'],result['metrics']['drag']['both_64px'])
        atomic(DIR/f'eval-{name}.json',json.dumps(result,indent=2))
        atomic(DIR/f'pred-{name}.jsonl',''.join(json.dumps(dict(image=r['image'],action=a.tolist()),
               allow_nan=False)+'\n' for r,a in zip(inputs[0],pred,strict=True)))
