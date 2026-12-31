"""Isolated screenshot-only experiments. No game process, no writes to active models."""
from pathlib import Path
import argparse,copy,hashlib,json,math,os,time
import torch
from torch import nn
import torch.nn.functional as F
from sts2_final_fit import OUT,ROOT,checked,sha,save,blend
from sts2_unified_cache import read,folder,N,data
from sts2_unified import selected,measure,Shared,block,geometry,endpoints,denorm
from sts2_selfplay_loop import write

LAB=ROOT/'small-lab'
LAB.mkdir(parents=True,exist_ok=True)
BASE=OUT/'final.pt'

def setup():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.22)
    checked()
    if sha(BASE)!=json.loads((OUT/'final.json').read_bytes())['sha256']:
        raise ValueError('Baseline changed')

def teacher():
    net=selected('supervised')
    net.load_state_dict(torch.load(BASE,weights_only=True,map_location='cpu'))
    return net.eval().requires_grad_(False)

def stream(name):
    rows=read(name)
    d=folder(name,rows)
    if int((d/'done').read_text())!=len(rows):raise ValueError('Incomplete input')
    for i in range(0,len(rows),N):
        t=torch.load(d/f'{i:06}.pt',map_location='cpu',weights_only=True)
        yield t['x'],t['q'],torch.tensor([r['action'] for r in rows[i:i+N]])

def rgb(net,x):
    return net.rgb(x.permute(0,3,1,2).float()/127.5-1)

def split(net,x,q):
    fine=torch.cat([rgb(net,x),net.grid.T.reshape(1,2,54,96).expand(len(x),-1,-1,-1)],1)
    mid=net.mid(fine)
    vision=net.qwen(q.permute(0,3,1,2).float()) if hasattr(net,'qwen') else net.student(mid)
    return fine,mid,vision

def fuse(net,fine,mid,vision):
    upsample=lambda a,size:F.interpolate(a,size=size,mode='bilinear',align_corners=False)
    mixed=net.fuse(torch.cat([mid,upsample(vision,mid.shape[-2:])],1))
    mixed=net.relational(mixed.flatten(2).transpose(1,2)).transpose(1,2).reshape_as(mixed)
    h=net.global_pool(mixed)
    f=net.fine(torch.cat([fine,upsample(mixed,(54,96))],1))
    gain,bias=net.modulate(h)[:,:,None,None].chunk(2,1)
    f=f*(1+gain.tanh())+bias
    return h.float(),f.float(),net.down(f).flatten(1).float()

def release(net,h,f,press):
    grid=net.grid.T.reshape(1,2,54,96).expand(len(h),-1,-1,-1)
    local=F.grid_sample(f,press[:,None,None]*2-1,align_corners=False).flatten(1)
    query=net.query(torch.cat([h,local,press],1))
    delta=grid-press[:,:,None,None]
    near=torch.exp(-.5*(delta*net.scale[None,:,None,None]).square().sum(1,keepdim=True))
    return net.release(torch.cat([f*(1+query.tanh()[:,:,None,None]),grid,delta,near],1)).flatten(1).float()

def integrate(net,h,xy,steps,*,normalization=None):
    goal=geometry(xy)@net.basis
    a=torch.zeros_like(goal)
    for j in range(steps):
        a=a+net.velocity(a,a.new_full((len(a),1),j/steps),goal,h)/steps
    z=a.reshape(-1,32,4)
    if hasattr(net,'scale_flow'):
        return z/net.scale_flow+net.shift_flow
    if normalization is not None:
        scale,shift=normalization
        return z/scale+shift
    return denorm(z)

class Tiny(Shared):
    def __init__(self,teacher,*,device='cuda'):
        super().__init__('supervised')
        if teacher is not None:self.load_state_dict(teacher.state_dict())
        del self.qwen,self.identity
        self.requires_grad_(False)
        self.student=nn.Sequential(block(64,96),block(96,96),block(96,96),
            nn.AdaptiveAvgPool2d((10,18)),block(96,64),nn.Conv2d(64,48,1))
        self.to(device).eval()
    def visual(self,x,q=None,press=None,labels=None):
        h,f,d=fuse(self,*split(self,x,None))
        if press is None:press=self.location(d)
        return h,d,release(self,h,f,press),press,0.

def collect(net):
    n=len(read('train'))
    arr=[torch.empty((n,*s),dtype=t) for s,t in [((216,384,3),torch.uint8),((4,),torch.float),
        ((48,10,18),torch.float16),((2,5184),torch.float16)]]
    i=0
    with torch.no_grad():
        for x,q,y in stream('train'):
            for xb,qb,yb in zip(x.split(32),q.split(32),y.split(32)):
                xy=endpoints(yb.cuda())
                fine,mid,v=split(net,xb.cuda(),qb.cuda())
                h,f,down=fuse(net,fine,mid,v)
                up=release(net,h,f,xy[:,:2])
                for a,t in zip(arr,(xb,xy,v,torch.stack([down,up],1))):
                    a[i:i+len(xb)].copy_(t)
                i+=len(xb)
    assert i==n
    print('train targets ready',n,flush=True)
    return arr

def load_tiny(model,name):
    m=Tiny(model)
    m.load_state_dict(torch.load(LAB/(name+'.pt'),weights_only=True,map_location='cpu'))
    return m.eval().requires_grad_(False)

def train(mode,net,arr,v,epochs,seed):
    torch.manual_seed(seed)
    student=Tiny(net)
    avg=copy.deepcopy(student).requires_grad_(False)
    params=list(student.student.parameters())
    opt=torch.optim.AdamW(params,lr=.001,weight_decay=.01)
    n=len(arr[0])
    history=[]
    name=f'{mode}-{seed}'
    best=-1e9
    student.student.train()
    t0=time.monotonic()
    for ep in range(1,epochs+1):
        opt.param_groups[0]['lr']=.001*(.05+.95*math.cos(math.pi*(ep-1)/(2*epochs))**2)
        for idx in torch.randperm(n).split(48):
            x,xy,vref,dref=[a[idx].cuda(non_blocking=True) for a in arr]
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                fine,mid,vision=split(student,x,None)
                h,f,down=fuse(student,fine,mid,vision)
                up=release(student,h,f,xy[:,:2])
            raw=torch.stack([down,up],1)
            target=(-.5*((xy.view(-1,2,1,2)-net.grid)*net.scale/.8).square().sum(-1)).softmax(-1)
            hard=-(target*raw.log_softmax(-1)).sum(-1).mean()
            soft=F.kl_div((raw/1.5).log_softmax(-1),(dref.float()/1.5).softmax(-1),
                          reduction='batchmean')*1.125
            feature=F.mse_loss(vision.float(),vref.float())/(vref.float().square().mean()+1e-5)
            loss={'hard':hard,'kd':hard+.9*soft+1.5*feature,'feature':hard+1.5*feature}[mode]
            loss.backward()
            nn.utils.clip_grad_norm_(params,2.,error_if_nonfinite=True)
            opt.step()
            blend(avg.student,student.student,.06)
            with torch.no_grad():
                for a,b in zip(avg.student.buffers(),student.student.buffers()):a.copy_(b)
        m=measure(avg,v)[0]
        score=m['score']
        if score>best:
            best=score
            save(LAB/(name+'.pt'),avg)
        info=dict(epoch=ep,**m,elapsed=round(time.monotonic()-t0,2),peak_mib=round(torch.cuda.max_memory_reserved()/2**20))
        print(name,info,flush=True)
        history.append(info)
        write(LAB/(name+'.json'),dict(mode=mode,seed=seed,epochs=epochs,params=sum(p.numel() for p in avg.parameters()),
            trainable=sum(p.numel() for p in params),base=sha(BASE),history=history))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--modes',nargs='+',default=['kd','hard','feature'])
    p.add_argument('--epochs',type=int,default=10)
    p.add_argument('--seeds',nargs='+',type=int,default=[42])
    a=p.parse_args()
    setup()
    net=teacher()
    v=data('val')
    print('base',measure(net,v)[0],flush=True)
    arr=collect(net)
    for seed in a.seeds:
        for mode in a.modes:train(mode,net,arr,v,a.epochs,seed)
