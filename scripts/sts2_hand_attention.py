"""Compare joint hand/context scoring with the frozen local drag baseline."""
import argparse
import hashlib
import json
import os
import time
import torch
from torch import nn
import numpy as np
from sts2_ground_cache import BASE,DATA,rows_for,atomic,key
from sts2_grounded import Grounded,images,labels
from sts2_ground_eval import drags
from sts2_spatial_eval import scores
from sts2_mouse_infer import decode

WORK=BASE/'attention'
WORK.mkdir(exist_ok=True)


class Attentive(Grounded):
    def __init__(self):
        super().__init__()
        self.tokens=nn.Linear(96+2,128)
        self.ctx=nn.Linear(256,128)
        self.cross=nn.ModuleList(nn.TransformerEncoderLayer(
            128,4,256,dropout=.08,batch_first=True,norm_first=True,activation='gelu') for _ in range(2))
        self.order=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,1))
        self.target_shift=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,40))

    def score(self,local,context,aux,world,pos):
        pick,enemy=super().score(local,context,aux,world,pos)
        tokens=self.tokens(torch.cat([local,aux],-1))
        x=torch.cat([self.ctx(context)[:,None,:],tokens],1)
        pad=torch.cat([torch.zeros_like(pos[:,:1],dtype=torch.bool),pos==0],1)
        for layer in self.cross:x=layer(x,src_key_padding_mask=pad)
        return pick+self.order(x[:,1:]).squeeze(-1),enemy+.35*self.target_shift(x[:,0])


def data():
    train=rows_for('train')
    finish=rows_for('finish')
    if {r['image'] for r in train}&{r['image'] for r in finish}:raise ValueError('duplicate image')
    rows=train+finish
    file=WORK/'labels.pt'
    if not file.exists():
        torch.save(dict(version=key(rows),d=labels(rows)),WORK/'labels.tmp')
        os.replace(WORK/'labels.tmp',file)
    contents=torch.load(file,weights_only=True,map_location='cpu')
    if contents['version']!=key(rows):raise ValueError('changed input data')
    d=contents['d']
    ids=d['ids']
    x=torch.cat([images('train',train,ids[ids<len(train)]),images('finish',finish,ids[ids>=len(train)]-len(train))])
    return x,d


def validation_data(name):
    rows=rows_for(name)
    prev=list(map(json.loads,(BASE/'ui'/f'pred-{name}.jsonl').read_bytes().splitlines()))
    if [r['image'] for r in rows]!=[r['image'] for r in prev]:raise ValueError('order mismatch')
    baseline=np.array([r['action'] for r in prev])
    mask=drags(baseline)
    return rows,images(name,rows,torch.from_numpy(np.flatnonzero(mask))),mask,baseline


def evaluate(model,inputs):
    rows,x,mask,prev=inputs
    pred=prev.copy()
    model.eval()
    pred[mask]=torch.cat([model.sample(part) for part in x.split(64)]).cpu().numpy()
    metrics=scores(rows,pred)
    rejected=sum('rejected' in decode(a,[0,0,1920,1080]) for a in pred)
    score=metrics['drag']['both_32px']+metrics['drag']['both_64px']-2*rejected/mask.sum()
    return dict(score=float(score),metrics=metrics,rejected=rejected),pred


def save_predictions(name,rows,pred):
    atomic(WORK/f'pred-{name}.jsonl',''.join(json.dumps(dict(image=r['image'],action=a.tolist()),
           allow_nan=False)+'\n' for r,a in zip(rows,pred,strict=True)))


def train(epochs):
    torch.manual_seed(42)
    x,d=data()
    val=validation_data('val')
    model=Attentive().cuda()
    for k in ('loc','centers','play','basis'):getattr(model,k).copy_(d[k])
    opt=torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.008)
    values={k:d[k].cuda() for k in ('counts','selected','kind','card','enemy','board','y')}
    print(len(x),'training examples',flush=True)
    history={}
    for ep in range(1,epochs+1):
        ck=WORK/f'epoch-{ep}.pt'
        if ck.exists():
            st=torch.load(ck,map_location='cpu',weights_only=True)
            model.load_state_dict(st['model'])
            opt.load_state_dict(st['optimizer'])
            torch.cuda.set_rng_state(st['rng'])
            history[ep]=st['stats']
            continue
        start=time.monotonic()
        model.train()
        losses=[]
        for group in opt.param_groups:group['lr']=.0008 if ep<=6 else .0003
        for index in torch.randperm(len(x),device='cuda').split(48):
            opt.zero_grad(set_to_none=True)
            loss=model.loss(x[index],{k:v[index] for k,v in values.items()})
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        stats,pred=evaluate(model,val)
        stats['loss']=float(np.mean(losses))
        history[ep]=stats
        print(ep,round(time.monotonic()-start,2),stats['loss'],stats['metrics']['drag']['both_64px'],
              'invalid',stats['rejected'],flush=True)
        torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.cuda.get_rng_state(),
                        stats=stats),WORK/'epoch.tmp')
        os.replace(WORK/'epoch.tmp',ck)
        atomic(WORK/'progress.json',json.dumps(history,indent=2))
    best=max(history,key=lambda i:history[i]['score'])
    digest=hashlib.sha256((WORK/f'epoch-{best}.pt').read_bytes()).hexdigest()
    atomic(WORK/'selection.json',json.dumps(dict(epoch=best,sha256=digest)))
    _,pred=evaluate(selected(),val)
    save_predictions('val',val[0],pred)


def selected():
    cfg=json.loads((WORK/'selection.json').read_bytes())
    ck=WORK/f"epoch-{cfg['epoch']}.pt"
    if hashlib.sha256(ck.read_bytes()).hexdigest()!=cfg['sha256']:raise ValueError('checkpoint mismatch')
    m=Attentive()
    m.load_state_dict(torch.load(ck,weights_only=True,map_location='cpu')['model'])
    return m.cuda().eval()


if __name__=='__main__':
    torch.set_num_threads(2)
    p=argparse.ArgumentParser()
    p.add_argument('--test',action='store_true')
    p.add_argument('--epochs',type=int,default=10)
    a=p.parse_args()
    if a.test:
        data_test=validation_data('test')
        result,pred=evaluate(selected(),data_test)
        atomic(WORK/'eval-test.json',json.dumps(result,indent=2))
        save_predictions('test',data_test[0],pred)
        print('accuracy',result['metrics']['all']['both_64px'],result['metrics']['drag']['both_64px'])
    else:train(a.epochs)
