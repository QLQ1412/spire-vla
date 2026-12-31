"""Train screen-space heatmaps and a conditional flow for noncombat clicks."""
from collections import Counter
import argparse,json,os,time
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from sts2_ui_cache import UI,DATA,ui_rows,key,atomic
from sts2_spatial_flow import norm,denorm


def tensors(name,rows,mask):
    d=UI/(name+'-'+key(rows)[:16])
    if json.loads((d/'complete.json').read_bytes())['key']!=key(rows):raise ValueError('stale cache')
    x=torch.empty(int(mask.sum()),144,256,3,dtype=torch.uint8,device='cuda')
    j=0
    for i in range(0,len(rows),256):
        block=np.load(d/f'{i:06}.npy',allow_pickle=False)
        part=block[mask[i:i+len(block)]]
        x[j:j+len(part)].copy_(torch.from_numpy(part))
        j+=len(part)
    assert j==len(x)
    return x


def tags(rows):
    cmds=[(DATA/r['image']).with_suffix('.cmd').read_text(encoding='utf8').split()[1:] for r in rows]
    return ['combat' if len(cmd)>1 or cmd[0].startswith(('NEndTurnButton','NPotion')) else cmd[0].split(':')[0] for cmd in cmds]


def layer(a,b,s=1):
    return nn.Sequential(nn.Conv2d(a,b,3,s,1,bias=False),nn.BatchNorm2d(b),nn.SiLU())


class UIFlow(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(layer(3,16,2),layer(16,24),layer(24,32,2),layer(32,32))
        self.fine=nn.Sequential(layer(34,48),layer(48,48))
        self.coarse=nn.Sequential(layer(48,64,2),layer(64,64),layer(64,96,2),layer(96,96))
        self.context=nn.Sequential(nn.AdaptiveAvgPool2d((3,5)),nn.Flatten(),nn.Linear(1440,128),nn.LayerNorm(128),nn.SiLU())
        self.task=nn.Linear(128,24)
        self.heatmap=nn.Sequential(layer(48+96,48),layer(48,32),nn.Conv2d(32,1,1))
        self.correct=nn.Sequential(nn.Linear(128*3+16,256),nn.SiLU(),nn.Linear(256,128))
        self.register_buffer('basis',torch.zeros(3,128))
        y,x=torch.meshgrid((torch.arange(36)+.5)/36,(torch.arange(64)+.5)/64,indexing='ij')
        self.register_buffer('grid',torch.stack((x,y),-1).reshape(-1,2))

    def visual(self,x):
        f=self.stem((x.float()/127.5-1).permute(0,3,1,2))
        coords=self.grid.T.reshape(1,2,36,64).expand(len(f),-1,-1,-1)
        high=self.fine(torch.cat([f,coords],1))
        low=self.coarse(high)
        h=self.context(low)
        heat=self.heatmap(torch.cat([high,F.interpolate(low,size=(36,64),mode='bilinear',align_corners=False)],1))
        return h,self.task(h),heat.flatten(1)

    def velocity(self,x,t,h,target):
        goal=torch.cat([target,torch.ones_like(t)],1)@self.basis
        phase=t*torch.arange(1,9,device=x.device)*torch.pi
        drift=goal+(.01*t-(1-t))/((1-t).square()+.01*t.square())*(x-t*goal)
        return drift+self.correct(torch.cat([h,x,goal,phase.sin(),phase.cos()],1))

    def objective(self,x,y,kind):
        h,logits,heat=self.visual(x)
        keep=kind!=0
        ce=F.cross_entropy(logits,kind)
        if not keep.any():return ce
        target=y[keep,-1,:2]
        d=(target[:,None,:]-self.grid)*target.new_tensor([64,36])
        weights=(-.5*d.square().sum(-1)/.65**2).softmax(-1)
        loc=F.cross_entropy(heat[keep],weights)
        clean=norm(y[keep]).flatten(1)
        t=torch.rand(len(clean),1,device=x.device)
        z=torch.randn_like(clean)
        pred=self.velocity(z.lerp(clean,t),t,h[keep],target)
        return loc+ce+.5*F.mse_loss(pred,clean-z)

    @torch.inference_mode()
    def predict(self,x,target=None):
        h,logits,heat=self.visual(x)
        center=self.grid[heat.argmax(1)]
        delta=((self.grid-center[:,None,:])*center.new_tensor([64,36])).square().sum(2)
        pos=heat.masked_fill(delta>5,-1e4).softmax(-1)@self.grid
        if target is not None:
            pos=target.to(pos)
        y=torch.zeros(len(x),128,device=x.device)
        for i in range(12):
            y=y+self.velocity(y,y.new_full((len(x),1),i/12),h,pos)/12
        return logits.softmax(1),denorm(y.reshape(-1,32,4))


def prepare(name):
    rows=ui_rows(name)
    labels=tags(rows)
    mask=np.ones(len(rows),bool)
    if name=='train':
        mask=np.array([k!='combat' or i%5==1 for i,k in enumerate(labels)])
    x=tensors(name,rows,mask)
    y=torch.tensor([r['action'] for r,ok in zip(rows,mask) if ok],device='cuda')
    return x,y,[k for k,ok in zip(labels,mask) if ok]


@torch.inference_mode()
def validation(net,names,samples):
    x,y,tags=samples
    net.eval()
    probs,actions=map(torch.cat,zip(*(net.predict(part) for part in x.split(64))))
    ui=probs[:,0]<.1
    kinds=np.array(tags)
    dev=((actions[:,-1,:2]-y[:,-1,:2])*x.new_tensor([1920.,1080.],dtype=torch.float32)).norm(dim=1)
    hit=((dev<=32)&ui).cpu().numpy()
    fp=ui.cpu().numpy()&(kinds=='combat')
    by={k:round(float(hit[kinds==k].mean()),4) for k in sorted(set(tags)) if k!='combat'}
    score=float(hit[kinds!='combat'].sum()-fp.sum()*3)
    return dict(score=score,hit32=by,combat_false=int(fp.sum()))


def train(epochs):
    torch.manual_seed(77)
    x,y,labels=prepare('train')
    names=['combat']+sorted(set(labels)-{'combat'})
    kind=torch.tensor([names.index(k) for k in labels],device='cuda')
    print('samples',Counter(labels),flush=True)
    val=prepare('val')
    extra=prepare('suppval')
    net=UIFlow().cuda()
    clicks=y[kind!=0]
    z=torch.cat([clicks[:,-1,:2],torch.ones(len(clicks),1,device='cuda')],1)
    net.basis.copy_(torch.linalg.lstsq(z.cpu().double(),norm(clicks).flatten(1).cpu().double()).solution.float())
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.005)
    history={}
    for ep in range(1,epochs+1):
        path=UI/f'ui-{ep}.pt'
        if path.exists():
            state=torch.load(path,map_location='cpu',weights_only=True)
            assert state['names']==names
            net.load_state_dict(state['model'])
            opt.load_state_dict(state['opt'])
            torch.cuda.set_rng_state(state['rng'])
            history[ep]=state['scores']
            continue
        net.train()
        start=time.monotonic()
        losses=[]
        for idx in torch.randperm(len(x),device='cuda').split(48):
            opt.zero_grad(set_to_none=True)
            loss=net.objective(x[idx],y[idx],kind[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        a=validation(net,names,val)
        b=validation(net,names,extra)
        history[ep]=dict(val=a,suppval=b,score=a['score']+b['score'],loss=float(np.mean(losses)))
        print(ep,round(time.monotonic()-start,1),history[ep],flush=True)
        torch.save(dict(epoch=ep,names=names,model=net.state_dict(),opt=opt.state_dict(),
                   rng=torch.cuda.get_rng_state(),scores=history[ep]),UI/'ui.tmp')
        os.replace(UI/'ui.tmp',path)
        atomic(UI/'progress.json',json.dumps(history,indent=2))
    best=max(history,key=lambda e:history[e]['score'])
    atomic(UI/'selection.json',json.dumps(dict(epoch=best,metrics=history[best])))


def load_ui():
    ep=json.loads((UI/'selection.json').read_bytes())['epoch']
    state=torch.load(UI/f'ui-{ep}.pt',map_location='cpu',weights_only=True)
    net=UIFlow()
    net.load_state_dict(state['model'])
    return net.cuda().eval(),state['names']


if __name__=='__main__':
    torch.set_num_threads(2)
    p=argparse.ArgumentParser()
    p.add_argument('--epochs',type=int,default=8)
    train(p.parse_args().epochs)
