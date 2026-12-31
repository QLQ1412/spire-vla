"""Learn visible enemy locations and relative priority using training labels only."""
import argparse,json,os,time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sts2_ground_cache import BASE,DATA,rows_for,key,atomic
from sts2_grounded import images
from sts2_ui_flow import layer

DIR=BASE/'enemy'
DIR.mkdir(exist_ok=True)


def annotations(rows):
    info=[]
    for idx,row in enumerate(rows):
        p=DATA/row['image']
        cmd=p.with_suffix('.cmd').read_text().split()[1:]
        if len(cmd)!=2:continue
        enemies=[s.split() for s in p.with_suffix('.state').read_text().splitlines() if s.startswith('enemy:')]
        if not enemies or len(enemies)>8:continue
        hp=[int(k.split(':')[-1]) for k,_,_ in enemies]
        selected=next((i for i,a in enumerate(enemies) if a[0]==cmd[-1]),-1)
        xy=[[int(x)/1920,int(y)/1080] for k,x,y in enemies]
        info.append((idx,xy,hp,selected))
    n=len(info)
    xy=torch.zeros(n,8,2)
    hp=torch.full((n,8),999)
    for i,(_,a,b,_) in enumerate(info):
        xy[i,:len(a)]=torch.tensor(a)
        hp[i,:len(b)]=torch.tensor(b)
    return dict(xy=xy,hp=hp,chosen=torch.tensor([s[-1] for s in info]),ids=torch.tensor([s[0] for s in info]))


def prepare(name):
    rows=rows_for(name)
    path=DIR/(name+'-'+key(rows)[:16]+'.pt')
    if not path.exists():
        torch.save(annotations(rows),path.with_suffix('.tmp'))
        os.replace(path.with_suffix('.tmp'),path)
    d=torch.load(path,weights_only=True,map_location='cpu')
    x=images(name,rows,d['ids'])
    return x[:,92160:].contiguous(),{k:v.cuda() for k,v in d.items()}


class Enemy(nn.Module):
    def __init__(self):
        super().__init__()
        self.local=nn.Sequential(layer(3,24,2),layer(24,24),layer(24,48,2),layer(48,48),layer(48,64,2))
        self.mid=nn.Sequential(layer(66,64),layer(64,64))
        self.coarse=nn.Sequential(layer(64,96,2),layer(96,96),layer(96,96),layer(96,64))
        self.out=nn.Sequential(layer(128,64),layer(64,32),nn.Conv2d(32,3,1))
        y,x=torch.meshgrid((torch.arange(20)+.5)/20,(torch.arange(30)+.5)/30,indexing='ij')
        self.register_buffer('grid',torch.stack([.5+.5*x,.2+.6*y],-1).reshape(-1,2))
        self.register_buffer('px',torch.tensor([1920.,1080.]))

    def forward(self,x):
        x=x[:,-38400*3:].reshape(-1,160,240,3).permute(0,3,1,2).float()/127.5-1
        feat=self.local(x)
        f=self.mid(torch.cat([feat,self.grid.T.reshape(1,2,20,30).expand(len(x),2,20,30)],1))
        g=F.interpolate(self.coarse(f),size=(20,30),mode='bilinear',align_corners=False)
        return self.out(torch.cat([f,g],1)).flatten(2).unbind(1)

    def loss(self,x,d):
        policy,visible,low=self(x)
        dist=((self.grid[None,None,:,:]-d['xy'][:,:,None,:])*self.px).square().sum(-1)
        probs=(-dist/(2*24**2)).softmax(-1)
        # Some encounters have effectively unlimited HP. Padding has no coordinates.
        present=(d['xy'].abs().sum(-1)>0).float()
        all_loc=(probs*present[:,:,None]).sum(1)/present.sum(1,keepdim=True)
        priority=(-d['hp'].float()/4).masked_fill(present==0,-torch.inf)
        weak=(priority.softmax(-1)[:,:,None]*probs).sum(1)
        mask=d['chosen']>=0
        target=probs[torch.arange(len(x),device=x.device),d['chosen'].clamp_min(0)]
        actions=F.cross_entropy(policy,target,reduction='none')
        return (F.cross_entropy(visible,all_loc)+F.cross_entropy(low,weak)+
                (actions*mask*(1+(present.sum(1)>1))).sum()/mask.sum().clamp_min(1))

    @torch.inference_mode()
    def predict(self,x):
        policy,visible,low=self(x)
        combined=policy+.2*visible+.35*low
        center=self.grid[combined.argmax(1)]
        dist=((center[:,None]-self.grid)*self.px).square().sum(2)
        return combined.masked_fill(dist>65**2,-1e5).softmax(1)@self.grid


def evaluate(net,data):
    net.eval()
    x,d=data
    up=torch.cat([net.predict(part) for part in x.split(64)])
    dist=((up[:,None]-d['xy'])*net.px).norm(dim=2)
    i=torch.arange(len(x),device=x.device)
    attack=d['chosen']>=0
    present=d['xy'].abs().sum(-1)>0
    hp=d['hp'].masked_fill(~present,torch.iinfo(torch.long).max)
    multi=present.sum(1)>1
    hit=dist[i,d['chosen'].clamp_min(0)]<=64
    best=(dist.min(1).values<64)&(hp[i,dist.argmin(1)]==hp.min(1).values)
    return dict(n=int(attack.sum()),hit=int((hit&attack).sum()),multi_n=int((multi&attack).sum()),
                multi_hit=int((hit&multi&attack).sum()),lowest=int((best&multi&attack).sum()),
                hit32=int(((dist[i,d['chosen'].clamp_min(0)]<=32)&attack).sum()))


def train(epochs):
    torch.manual_seed(138)
    a,b=prepare('train'),prepare('finish')
    x=torch.cat([a[0],b[0]])
    d={k:torch.cat([a[1][k],b[1][k]]) for k in a[1]}
    del a,b
    val=prepare('val')
    net=Enemy().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    runs={}
    for ep in range(1,epochs+1):
        file=DIR/f'epoch-{ep}.pt'
        if file.exists():
            state=torch.load(file,map_location='cpu',weights_only=True)
            net.load_state_dict(state['model'])
            opt.load_state_dict(state['opt'])
            torch.cuda.set_rng_state(state['rng'])
            runs[ep]=state['val']
            continue
        net.train()
        for g in opt.param_groups:g['lr']=.001 if ep<=6 else .00025
        for i in torch.randperm(len(x),device='cuda').split(64):
            opt.zero_grad(set_to_none=True)
            loss=net.loss(x[i],{k:v[i] for k,v in d.items()})
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            opt.step()
        v=evaluate(net,val)
        runs[ep]=v
        print(ep,v,flush=True)
        torch.save(dict(model=net.state_dict(),val=v,opt=opt.state_dict(),rng=torch.cuda.get_rng_state()),DIR/'epoch.tmp')
        os.replace(DIR/'epoch.tmp',file)
    best=max(runs,key=lambda n:(runs[n]['hit']+runs[n]['multi_hit'],runs[n]['hit32']))
    atomic(DIR/'selection.json',json.dumps(dict(epoch=best,history=runs),indent=2))


def selected():
    ep=json.loads((DIR/'selection.json').read_bytes())['epoch']
    net=Enemy()
    net.load_state_dict(torch.load(DIR/f'epoch-{ep}.pt',weights_only=True,map_location='cpu')['model'])
    return net.cuda().eval()


if __name__=='__main__':
    torch.set_num_threads(2)
    p=argparse.ArgumentParser()
    p.add_argument('--epochs',type=int,default=10)
    p.add_argument('--test',action='store_true')
    args=p.parse_args()
    if args.test:print(evaluate(selected(),prepare('test')))
    else:train(args.epochs)
