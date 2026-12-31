"""Find reachable map nodes from a screenshot; only training and audit read annotations."""
import json,os
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from sts2_ui_flow import layer,UIFlow,tensors,load_ui
from sts2_ui_cache import BASE,DATA,ui_rows,thumbnail,atomic

WORK=BASE/'map'
WORK.mkdir(exist_ok=True)


def examples(name):
    rows=ui_rows(name)
    file=WORK/f'{name}.json'
    if not file.exists():
        labels={}
        for r in rows:
            p=DATA/r['image']
            cmd=p.with_suffix('.cmd').read_text().split()[1]
            if not cmd.startswith('map:'):continue
            choices={k:[int(x)/1920,int(y)/1080] for k,x,y in
                     (s.split() for s in p.with_suffix('.state').read_text().splitlines() if s.startswith('map:'))}
            if cmd not in choices:raise ValueError('Missing map target')
            labels[r['image']]=[choices[cmd]]+[v for k,v in choices.items() if k!=cmd]
        atomic(file,json.dumps(labels))
    labels=json.loads(file.read_bytes())
    mask=np.array([r['image'] in labels for r in rows])
    x=tensors(name,rows,mask)
    xy=torch.zeros((len(x),8,2))
    for i,r in enumerate([r for r,m in zip(rows,mask) if m]):
        pts=labels[r['image']]
        if len(pts)>8:raise ValueError('Too many choices')
        xy[i,:len(pts)]=torch.tensor(pts)
    return x,xy.cuda()


class Reachable(UIFlow):
    def __init__(self):
        super().__init__()
        self.heatmap[-1]=nn.Conv2d(32,2,1)
        self.register_buffer('px',torch.tensor([1920.,1080.]))

    def scores(self,x):
        return self.visual(x)[2].reshape(len(x),2,-1).unbind(1)

    def loss(self,x,xy):
        valid=xy[:,:,0]>0
        flip=torch.rand(len(x),device=x.device)<.5
        x=x.clone()
        x[flip]=x[flip].flip(2)
        xy=xy.clone()
        xy[flip,:,0]=1-xy[flip,:,0]
        # Translation keeps the map spacing but varies the camera scroll.
        dy=int(torch.randint(-7,8,(1,)).item())
        x=x.roll(dy,1)
        xy[:,:,1]+=dy/144.
        d=((xy[:,:,None]-self.grid)*self.px).square().sum(-1)
        goal=(-d/(2*18**2)).softmax(-1)
        all_nodes,preference=self.scores(x)
        reachable=(goal*valid[:,:,None]).sum(1)/valid.sum(1,keepdim=True)
        return F.cross_entropy(all_nodes,reachable)+.4*F.cross_entropy(preference,goal[:,0])

    @torch.inference_mode()
    def refine(self,x,candidate):
        all_nodes,prefer=self.scores(x)
        score=all_nodes+.15*prefer
        d=((candidate[:,None]-self.grid)*self.px).norm(dim=2)
        # Preserve existing choices whenever a reachable peak supports them.
        near=all_nodes.masked_fill(d>52,-1e5).amax(1)
        peak=self.grid[all_nodes.argmax(1)]
        off_row=(candidate[:,1]-peak[:,1]).abs()*1080>80
        replace=(near<all_nodes.amax(1)-2.8) | (off_row & (near<all_nodes.amax(1)-1))
        score=torch.where(off_row[:,None],all_nodes,score)
        center=self.grid[score.argmax(1)]
        local=((self.grid-center[:,None])*self.px).norm(dim=2)<=52
        best=score.masked_fill(~local,-1e5).softmax(1)@self.grid
        return torch.where(replace[:,None],best,candidate),replace


@torch.inference_mode()
def measure(model,samples):
    x,xy,base=samples
    model.eval()
    y,change=model.refine(x,base)
    def metrics(pos):
        d=((xy-pos[:,None])*model.px).norm(dim=2)
        return dict(any32=int((d.amin(1)<=32).sum()),exact32=int((d[:,0]<=32).sum()))
    return dict(n=len(x),before=metrics(base),after=metrics(y),changed=int(change.sum()))


def audit(name):
    x,xy=examples(name)
    net,_=load_ui()
    base=torch.cat([net.predict(a)[1][:,-1,:2] for a in x.split(32)])
    return x,xy,base


def selected():
    ep=json.loads((WORK/'selection.json').read_bytes())['epoch']
    net=Reachable()
    net.load_state_dict(torch.load(WORK/f'epoch-{ep}.pt',map_location='cpu',weights_only=True)['model'])
    return net.cuda().eval()


def train():
    torch.manual_seed(133)
    x,xy=examples('train')
    val=audit('val')
    net=Reachable().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    history={}
    for ep in range(1,21):
        ck=WORK/f'epoch-{ep}.pt'
        if ck.exists():
            st=torch.load(ck,map_location='cpu',weights_only=True)
            net.load_state_dict(st['model'])
            opt.load_state_dict(st['opt'])
            torch.cuda.set_rng_state(st['rng'])
            torch.set_rng_state(st['cpu_rng'])
            history[ep]=st['stats']
            continue
        net.train()
        if ep==13:opt.param_groups[0]['lr']=.0003
        losses=[]
        for ix in torch.randperm(len(x),device='cuda').split(32):
            opt.zero_grad(set_to_none=True)
            loss=net.loss(x[ix],xy[ix])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        v=measure(net,val)
        v['loss']=float(np.mean(losses))
        history[ep]=v
        if ep%5==0:print(ep,v,flush=True)
        torch.save(dict(model=net.state_dict(),stats=v,opt=opt.state_dict(),rng=torch.cuda.get_rng_state(),
                        cpu_rng=torch.get_rng_state()),WORK/'epoch.tmp')
        os.replace(WORK/'epoch.tmp',ck)
    best=max(history,key=lambda i:(history[i]['after']['any32'],history[i]['after']['exact32'],-history[i]['loss']))
    atomic(WORK/'selection.json',json.dumps(dict(epoch=best,history=history),indent=2))
    net=selected()
    report=measure(net,audit('test'))
    atomic(WORK/'test-maps.json',json.dumps(report,indent=2))
    print('selected',best,report)


if __name__=='__main__':
    torch.set_num_threads(2)
    train()
