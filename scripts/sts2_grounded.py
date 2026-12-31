"""Condition a drag flow on the hand and battlefield from the same screenshot."""
import argparse
import collections
import json
import os
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sts2_ground_cache import BASE,DATA,folder,key,rows_for,atomic
from sts2_spatial_flow import norm,denorm

SLOTS=10
TARGETS=40
CARDS=128


def labels(rows):
    # Capture metadata are used only to create training targets.
    tags=[]
    names={}
    targets=collections.defaultdict(collections.Counter)
    locations=collections.defaultdict(list)
    for i,r in enumerate(rows):
        path=DATA/r['image']
        cmd=path.with_suffix('.cmd').read_text(encoding='utf8').split()[1:]
        if len(cmd)!=2 or not cmd[0].startswith('hand:'):continue
        lines=path.with_suffix('.state').read_text().splitlines()
        hand=[s.split() for s in lines if s.startswith('hand:')]
        idx=[s[0] for s in hand].index(cmd[0])
        locations[len(hand)].append([int(s[1])/1920 for s in hand])
        cards=[names.setdefault(s[0].split(':')[2],len(names)) for s in hand]
        enemy=int(cmd[1].startswith('enemy:'))
        targets[cards[idx]][enemy]+=1
        tags.append((i,idx,cards,enemy))
    assert len(names)<CARDS and len(locations)==SLOTS
    loc=torch.zeros(SLOTS,SLOTS)
    for n,items in locations.items():loc[n-1,:n]=torch.tensor(items).median(0).values
    ids=torch.tensor([t[0] for t in tags])
    y=torch.tensor([rows[i]['action'] for i in ids.tolist()])
    mask=torch.tensor([t[-1] for t in tags]).bool()
    up=y[mask,-1,:2]
    centers=[up[0]]
    for _ in range(TARGETS-1):
        dist=torch.cdist(up*up.new_tensor([1.78,1]),torch.stack(centers)*up.new_tensor([1.78,1]))
        centers.append(up[dist.min(1).values.argmax()])
    centers=torch.stack(centers)
    for _ in range(6):
        classes=torch.cdist(up*up.new_tensor([1.78,1]),centers*up.new_tensor([1.78,1])).argmin(1)
        centers=torch.stack([up[classes==j].mean(0) if (classes==j).any() else centers[j] for j in range(TARGETS)])
    board=torch.zeros(len(tags),dtype=torch.long)
    board[mask]=classes
    counts=torch.tensor([len(t[2])-1 for t in tags])
    selected=torch.tensor([t[1] for t in tags])
    card=torch.full((len(tags),SLOTS),-100)
    kind=card.clone()
    for i,(_,idx,cards,enemy) in enumerate(tags):
        card[i,:len(cards)]=torch.tensor(cards)
        for j,c in enumerate(cards):
            if targets[c] and len(targets[c])==1:kind[i,j]=next(iter(targets[c]))
        kind[i,idx]=enemy
    # Regress the smooth motion basis from training trajectories, preserving
    # the exact left-button interval and learning variable down / up coordinates.
    t=y[:,:,2].argmax(1)
    down=y[torch.arange(len(y)),t,:2]
    z=torch.cat([torch.ones(len(y),1),down[:,:1],y[:,-1,:2]],1)
    basis=torch.linalg.lstsq(z.double(),norm(y).flatten(1).double()).solution.float()
    return dict(ids=ids,y=y,counts=counts,selected=selected,card=card,kind=kind,enemy=mask,
                board=board,loc=loc,centers=centers,play=y[~mask,-1,:2].mean(0),basis=basis,names=names)


def images(name,rows,ids=None):
    d=folder(name,rows)
    if json.loads((d/'complete.json').read_bytes())['key']!=key(rows):raise ValueError('cache mismatch')
    chosen=np.ones(len(rows),bool)
    if ids is not None:
        chosen[:]=False
        chosen[ids.numpy()]=True
    result=torch.empty((int(chosen.sum()),207360),dtype=torch.uint8,device='cuda')
    pos=0
    for i in range(0,len(rows),256):
        x=np.load(d/f'{i:06}.npy',allow_pickle=False)
        a=torch.from_numpy(x[chosen[i:i+len(x)]])
        result[pos:pos+len(a)].copy_(a)
        pos+=len(a)
    assert pos==len(result)
    return result


def conv(channels):
    layers=[]
    for a,b in zip(channels,channels[1:]):
        layers.extend([nn.Conv2d(a,b,3,2,1,bias=False),nn.BatchNorm2d(b),nn.SiLU(),
                       nn.Conv2d(b,b,3,1,1,bias=False),nn.BatchNorm2d(b),nn.SiLU()])
    return nn.Sequential(*layers)


class Grounded(nn.Module):
    def __init__(self):
        super().__init__()
        for name,shape in [('loc',(10,10)),('centers',(TARGETS,2)),('play',(2,)),('basis',(4,128))]:
            self.register_buffer(name,torch.zeros(shape))
        self.hand=conv([3,24,40,64])
        self.board=conv([3,16,32,48,64])
        self.handpool=nn.Sequential(nn.AdaptiveAvgPool2d((2,20)),nn.Flatten(),nn.Linear(2560,128),nn.LayerNorm(128),nn.SiLU())
        self.world=nn.Sequential(nn.Conv2d(64,12,1),nn.Flatten(),nn.Linear(1800,128),nn.LayerNorm(128),nn.SiLU())
        self.count=nn.Linear(128,10)
        self.enemy=nn.Linear(128,TARGETS)
        self.local=nn.Sequential(nn.Linear(64*5*5,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,96),nn.SiLU())
        self.card=nn.Linear(96,CARDS)
        self.kind=nn.Linear(96,2)
        self.pick=nn.Sequential(nn.Linear(96+256+2,128),nn.SiLU(),nn.Linear(128,1))
        self.correction=nn.Sequential(nn.Linear(128+128+256+16,256),nn.SiLU(),nn.Linear(256,128))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def visual(self,x,count=None):
        features=None
        if isinstance(x,tuple):x,features=x
        b=len(x)
        x=x.float()/127.5-1
        hand=self.hand(x[:,:92160].reshape(b,64,480,3).permute(0,3,1,2))
        world=self.world(self.board(x[:,92160:].reshape(b,160,240,3).permute(0,3,1,2)))
        handpool=self.handpool(hand)
        if features is not None:
            world=self.merge_world(world,features)
        context=torch.cat([handpool,world],1)
        counts=self.count(handpool)
        if count is None:count=counts.argmax(1)
        pos=self.loc[count]
        gridx=2*pos[:,:,None,None]-1+torch.linspace(-.068,.068,5,device=x.device)[None,None,None,:]
        gridy=torch.linspace(-.65,.84,5,device=x.device)[None,None,:,None]
        grid=torch.stack(torch.broadcast_tensors(gridx,gridy),-1).reshape(b,50,5,2)
        local=F.grid_sample(hand,grid,align_corners=False).reshape(b,64,10,25).permute(0,2,1,3)
        local=self.local(local.flatten(2))
        aux=torch.stack([pos,count[:,None].expand(-1,10)/10],2)
        pick,enemy=self.score(local,context,aux,world,pos)
        return context,counts,pick.masked_fill(pos==0,-1e4),self.kind(local),self.card(local),enemy,pos

    def score(self,local,context,aux,world,pos):
        return self.pick(torch.cat([local,context[:,None,:].expand(-1,10,-1),aux],2)).squeeze(-1),self.enemy(world)

    def flow(self,x,t,goal,context):
        phase=t*torch.arange(1,9,device=x.device)*torch.pi
        residual=self.correction(torch.cat([x,goal,context,phase.sin(),phase.cos()],1))
        var=(1-t).square()+.1**2*t.square()
        return goal+(.1**2*t-(1-t))/var*(x-t*goal)+residual

    def goal(self,press,up):
        return torch.cat([torch.ones_like(press[:,None]),press[:,None],up],1)@self.basis

    def loss(self,x,d):
        h,n,p,k,c,e,pos=self.visual(x,d['counts'])
        y=norm(d['y']).flatten(1)
        up=d['y'][:,-1,:2]
        press=pos.gather(1,d['selected'][:,None])[:,0]
        goal=self.goal(press,up)
        t=torch.rand((len(y),1),device=y.device)
        z=torch.randn_like(y)
        v=self.flow(z.lerp(y,t),t,goal,h)
        mse=F.mse_loss(v,y-z)
        selected=F.cross_entropy(p,d.get('distribution',d['selected']))
        enemy=F.cross_entropy(e[d['enemy']],d['board'][d['enemy']]) if d['enemy'].any() else e.sum()*0
        loss=selected+enemy+F.cross_entropy(n,d['counts'])+F.cross_entropy(k.flatten(0,1),d['kind'].flatten())
        loss=loss+.6*F.cross_entropy(c.flatten(0,1),d['card'].flatten())+.25*mse
        return loss

    @torch.inference_mode()
    def sample(self,x,steps=16,enemy=None):
        h,n,p,k,c,e,pos=self.visual(x)
        i=torch.arange(len(h),device=h.device)
        j=p.argmax(1)
        target=k[i,j].argmax(1)
        destination=self.centers[e.argmax(1)] if enemy is None else enemy.predict(x[0] if isinstance(x,tuple) else x)
        up=torch.where(target[:,None].bool(),destination,self.play)
        goal=self.goal(pos[i,j],up)
        y=torch.zeros_like(goal)
        for s in range(steps):
            y=y+self.flow(y,y.new_full((len(y),1),s/steps),goal,h)/steps
        return denorm(y.reshape(-1,32,4))


def train(epochs):
    torch.manual_seed(42)
    rows=rows_for('train')
    label_file=BASE/'targets.pt'
    if not label_file.exists():
        torch.save(dict(labels=labels(rows),key=key(rows)),label_file)
    data=torch.load(label_file,map_location='cpu',weights_only=True)
    assert data['key']==key(rows)
    d=data['labels']
    x=images('train',rows,d['ids'])
    net=Grounded().cuda()
    for k in ('loc','centers','play','basis'):getattr(net,k).copy_(d[k])
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.005)
    values={k:d[k].cuda() for k in ('counts','selected','kind','card','enemy','board','y')}
    print('training gestures',len(x),'cards',len(d['names']),flush=True)
    start=0
    for ep in range(1,epochs+1):
        path=BASE/f'epoch-{ep}.pt'
        if path.exists():
            state=torch.load(path,map_location='cpu',weights_only=True)
            net.load_state_dict(state['model'])
            opt.load_state_dict(state['opt'])
            torch.cuda.set_rng_state(state['rng'])
            start=ep
    for ep in range(start+1,epochs+1):
        start_time=time.monotonic()
        net.train()
        losses=[]
        for index in torch.randperm(len(x),device='cuda').split(48):
            opt.zero_grad(set_to_none=True)
            loss=net.loss(x[index],{k:v[index] for k,v in values.items()})
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        tmp=BASE/'epoch.tmp'
        torch.save(dict(epoch=ep,model=net.state_dict(),opt=opt.state_dict(),rng=torch.cuda.get_rng_state()),tmp)
        os.replace(tmp,BASE/f'epoch-{ep}.pt')
        print(ep,np.mean(losses),time.monotonic()-start_time,flush=True)


if __name__=='__main__':
    torch.set_num_threads(3)
    p=argparse.ArgumentParser()
    p.add_argument('--epochs',type=int,default=1)
    train(p.parse_args().epochs)
