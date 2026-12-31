"""One screenshot -> one shared spatial network -> one 32x4 mouse flow.
No game phase, controls, teacher labels, retrieval or script-based action routing.
"""
import argparse,hashlib,json,os,time
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from sts2_unified_cache import ROOT,read,data,small
from sts2_spatial_flow import norm,denorm
from sts2_mouse_queue import atomic

OUT=ROOT/'shared'
OUT.mkdir(parents=True,exist_ok=True)
BS=48


def block(a,b,stride=1):
    return nn.Sequential(nn.Conv2d(a,b,3,stride,1,bias=False),nn.BatchNorm2d(b),nn.SiLU())


def endpoints(y):
    idx=y[:,:,2].argmax(1)
    return torch.cat((y[torch.arange(len(y),device=y.device),idx,:2],y[:,-1,:2]),1)


def geometry(points):
    # Derive trajectory geometry from the gesture itself, with no UI labels.
    a,b=points.chunk(2,1)
    d=(a-b).norm(dim=1,keepdim=True).mul(10).clamp(0,1)
    return torch.cat([torch.ones_like(d),a,d,b-a,a*d],1)


class Shared(nn.Module):
    def __init__(self,variant='shared'):
        super().__init__()
        self.variant=variant
        self.rgb=nn.Sequential(block(3,20,2),block(20,24),block(24,32,2),block(32,40))
        self.qwen=nn.Sequential(nn.Dropout2d(.1),nn.Conv2d(256,48,1),nn.BatchNorm2d(48),nn.SiLU(),block(48,48))
        self.mid=nn.Sequential(block(42,48,2),block(48,48),block(48,64,2))
        self.fuse=nn.Sequential(block(112,96),block(96,96),block(96,64))
        self.global_pool=nn.Sequential(nn.AdaptiveAvgPool2d((3,5)),nn.Flatten(),nn.Linear(960,160),nn.LayerNorm(160),nn.SiLU())
        self.fine=nn.Sequential(block(106,64),block(64,48))
        self.down=nn.Sequential(block(48,32),nn.Conv2d(32,1,1))
        self.query=nn.Sequential(nn.Linear(210,96),nn.SiLU(),nn.Linear(96,48))
        self.release=nn.Sequential(block(53,48),block(48,24),nn.Conv2d(24,1,1))
        self.correct=nn.Sequential(nn.Linear(128*2+160+16,384),nn.SiLU(),nn.Linear(384,256),nn.SiLU(),nn.Linear(256,128))
        nn.init.zeros_(self.correct[-1].weight)
        nn.init.zeros_(self.correct[-1].bias)
        yy,xx=torch.meshgrid((torch.arange(54)+.5)/54,(torch.arange(96)+.5)/96,indexing='ij')
        self.register_buffer('grid',torch.stack([xx,yy],-1).reshape(-1,2))
        self.register_buffer('scale',torch.tensor([96.,54.]))
        self.register_buffer('basis',torch.zeros(8,128))
        if variant in ('context','supervised'):
            self.modulate=nn.Sequential(nn.Linear(160,96),nn.SiLU(),nn.Linear(96,96))
            self.relational=nn.TransformerEncoderLayer(64,4,128,dropout=.05,
                                                       activation='gelu',batch_first=True,norm_first=True)
        if variant in ('supervised','auxiliary'):
            self.identity=nn.Sequential(nn.Linear(48,96),nn.SiLU(),nn.Linear(96,256))

    def fit_geometry(self,y):
        z=geometry(endpoints(y)).cpu().double()
        self.basis.copy_(torch.linalg.lstsq(z,norm(y).flatten(1).cpu().double()).solution.float())

    def location(self,logit):
        center=self.grid[logit.argmax(1)]
        d=((self.grid-center[:,None])*self.scale).square().sum(-1)
        return logit.float().masked_fill(d>6,-1e4).softmax(1)@self.grid

    def visual(self,x,q,press=None,labels=None):
        rgb=self.rgb(x.permute(0,3,1,2).float()/127.5-1)
        grid=self.grid.T.reshape(1,2,54,96).expand(len(x),-1,-1,-1)
        fine=torch.cat([rgb,grid],1)
        mid=self.mid(fine)
        vision=self.qwen(q.permute(0,3,1,2).float())
        upsample=lambda a,size:F.interpolate(a,size=size,mode='bilinear',align_corners=False)
        fused=self.fuse(torch.cat([mid,upsample(vision,mid.shape[-2:])],1))
        if self.variant in ('context','supervised'):
            fused=self.relational(fused.flatten(2).transpose(1,2)).transpose(1,2).reshape_as(fused)
        h=self.global_pool(fused)
        f=self.fine(torch.cat([fine,upsample(fused,(54,96))],1))
        if self.variant in ('context','supervised'):
            gain,bias=self.modulate(h)[:,:,None,None].chunk(2,1)
            f=f*(1+gain.tanh())+bias
        down=self.down(f).flatten(1).float()
        if press is None:press=self.location(down)
        local=F.grid_sample(f.float(),press[:,None,None]*2-1,align_corners=False).flatten(1)
        query=self.query(torch.cat([h,local,press],1))
        delta=grid-press[:,:,None,None]
        near=torch.exp(-.5*(delta*self.scale[None,:,None,None]).square().sum(1,keepdim=True))
        conditioned=f*(1+query.tanh()[:,:,None,None])
        up=self.release(torch.cat([conditioned,grid,delta,near],1)).flatten(1).float()
        aux=0.
        if labels is not None:
            pts,ids,prefs=labels
            grid=pts[:,:,None]*2-1
            v=F.grid_sample(f.float(),grid,align_corners=False).squeeze(-1).transpose(1,2)
            cls=F.cross_entropy(self.identity(v).transpose(1,2),ids,ignore_index=-1,reduction='sum')
            logits=F.grid_sample(down.view(-1,1,54,96),grid,align_corners=False)[:,0,:,0]
            rank=-(logits.masked_fill(ids<0,-1e4).log_softmax(1)*prefs).sum()
            aux=.15*cls/(ids>=0).sum().clamp_min(1)+.6*rank/len(x)
        return h.float(),down,up,press,aux

    def velocity(self,x,t,goal,h):
        phase=t*torch.arange(1,9,device=x.device)*torch.pi
        residual=self.correct(torch.cat([x,goal,h,phase.sin(),phase.cos()],1)).float()
        return goal+(.01*t-(1-t))/((1-t).square()+.01*t.square())*(x-t*goal)+residual

    def loss(self,x,q,y,labels=None):
        xy=endpoints(y)
        h,down,up,_,aux=self.visual(x,q,xy[:,:2],labels)
        def target(a):
            return (-.5*((a[:,None]-self.grid)*self.scale/.8).square().sum(-1)).softmax(1)
        loc=F.cross_entropy(down,target(xy[:,:2]))+F.cross_entropy(up,target(xy[:,2:]))
        y=norm(y).flatten(1)
        z=torch.randn_like(y)
        t=torch.rand((len(y),1),device=x.device)
        goal=(geometry(xy)@self.basis).float()
        vel=self.velocity(z.lerp(y,t),t,goal,h)
        flow=F.mse_loss(vel,y-z)
        return loc+.5*flow+aux,flow

    @torch.inference_mode()
    def sample(self,x,q):
        h,_,up,press,_=self.visual(x,q)
        target=torch.cat([press,self.location(up)],1)
        goal=geometry(target)@self.basis
        a=torch.zeros_like(goal)
        for j in range(16):
            a=a+self.velocity(a,a.new_full((len(a),1),j/16),goal,h)/16
        return denorm(a.reshape(-1,32,4))


def selected(variant='shared'):
    OUT=ROOT/variant
    meta=json.loads((OUT/'selection.json').read_bytes())
    ck=OUT/f"epoch-{meta['epoch']}.pt"
    if hashlib.sha256(ck.read_bytes()).hexdigest()!=meta['sha256']:raise ValueError('Checkpoint changed')
    net=Shared(variant)
    net.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True)['model'])
    return net.cuda().eval()


def predictor(variant='shared'):
    from sts2_fusion_cache import projection,project
    from sts2_spatial_cache import encoder,read_rgb
    from sts2_mouse_infer import steady_click
    projectors=projection()
    embed=encoder('cuda')
    net=selected(variant)
    @torch.inference_mode()
    def predict(path):
        with Image.open(path) as im:
            q=project(embed([read_rgb(im)]),projectors).half()
            x=torch.from_numpy(small(im))[None].cuda()
        return steady_click(net.sample(x,q)[0].cpu().numpy())
    return predict


def measure(net,values):
    from sts2_mouse_infer import decode,steady_click
    x,q,y=values
    net.eval()
    pred=np.concatenate([net.sample(a,b).cpu().numpy() for a,b in zip(x.split(32),q.split(32),strict=True)])
    pred=np.stack([steady_click(a) for a in pred])
    valid=np.array(['rejected' not in decode(a,(0,0,1920,1080)) for a in pred])
    def xy(a):
        down=a[np.arange(len(a)),(a[:,:,2]>.5).argmax(1),:2]
        return np.stack((down,a[:,-1,:2]),1)*[1920,1080]
    ref=xy(y.cpu().numpy())
    drag=np.linalg.norm(ref[:,0]-ref[:,1],axis=1)>200
    dist=np.linalg.norm(xy(pred)-ref,axis=2).max(1)
    hit=(dist<=64)&valid
    return dict(n=len(hit),hit=int(hit.sum()),hit32=int(((dist<=32)&valid).sum()),
        clicks=int((~drag).sum()),click_hit=int(hit[~drag].sum()),drags=int(drag.sum()),drag_hit=int(hit[drag].sum()),
        rejected=int((~valid).sum()),score=int(hit.sum())-2*int((~valid).sum())),pred


def train(epochs,out=OUT,keep=None,variant='shared'):
    torch.manual_seed(42)
    x,q,y=data('train')
    if keep is not None:
        if out==OUT:raise ValueError('Use a separate subset directory')
        idx=torch.tensor(keep,device=x.device)
        x,q,y=x[idx],q[idx],y[idx]
        torch.cuda.empty_cache()
    val=data('val')
    net=Shared(variant).cuda()
    labels=None
    if variant in ('supervised','auxiliary'):
        from sts2_unified_labels import targets
        labels=targets()
    net.fit_geometry(y)
    opt=torch.optim.AdamW(net.parameters(),lr=.0009,weight_decay=.008)
    history={}
    fingerprint=hashlib.sha256((ROOT/'manifest.json').read_bytes()).hexdigest()
    for ep in range(1,epochs+1):
        ck=out/f'epoch-{ep}.pt'
        if ck.exists():
            st=torch.load(ck,map_location='cpu',weights_only=True)
            if st['manifest']!=fingerprint:raise ValueError('Manifest changed')
            net.load_state_dict(st['model'])
            opt.load_state_dict(st['optimizer'])
            torch.cuda.set_rng_state(st['rng'])
            history[ep]=st['stats']
            continue
        net.train()
        start=time.monotonic()
        losses=[]
        for group in opt.param_groups:group['lr']=.0009 if ep<=5 else .0003 if ep<=9 else .0001
        for step,idx in enumerate(torch.randperm(len(x),device='cuda').split(BS)):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss,flow=net.loss(x[idx],q[idx],y[idx],None if labels is None else [a[idx] for a in labels])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            losses.append((loss.item(),flow.item()))
            if step%50==0:
                state=dict(epoch=ep,seen=min((step+1)*BS,len(x)),total=len(x),seconds=time.monotonic()-start)
                atomic(out/'progress.json',json.dumps(state))
                print(state,flush=True)
        v,_=measure(net,val)
        v.update(loss=float(np.mean(losses,axis=0)[0]),flow=float(np.mean(losses,axis=0)[1]),
                 seconds=time.monotonic()-start,peak_mib=round(torch.cuda.max_memory_reserved()/2**20))
        print('val',ep,v,flush=True)
        history[ep]=v
        torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),rng=torch.cuda.get_rng_state(),
                        manifest=fingerprint,stats=v),out/'epoch.tmp')
        os.replace(out/'epoch.tmp',ck)
        atomic(out/'progress.json',json.dumps(dict(epoch=ep,seen=len(x),total=len(x),metrics=v)))
        best=max(history,key=lambda k:(history[k]['score'],history[k]['hit32']))
        sha=hashlib.sha256((out/f'epoch-{best}.pt').read_bytes()).hexdigest()
        atomic(out/'selection.json',json.dumps(dict(epoch=best,sha256=sha,history=history),indent=2))


if __name__=='__main__':
    torch.set_num_threads(3)
    p=argparse.ArgumentParser()
    p.add_argument('--epochs',type=int,default=1)
    p.add_argument('--test',action='store_true')
    p.add_argument('--variant',choices=['shared','context','supervised','auxiliary'],default='shared')
    args=p.parse_args()
    OUT=ROOT/args.variant
    OUT.mkdir(exist_ok=True)
    if not args.test:train(args.epochs,out=OUT,variant=args.variant)
    else:
        stats,pred=measure(selected(args.variant),data('test'))
        ep=json.loads((OUT/'selection.json').read_bytes())['epoch']
        print('test',ep,stats)
        atomic(OUT/f'test-{ep}.json',json.dumps(stats,indent=2))
        atomic(OUT/f'pred-{ep}.jsonl',''.join(json.dumps(dict(image=r['image'],action=a.tolist()),allow_nan=False)+'\n'
              for r,a in zip(read('test'),pred,strict=True)))
