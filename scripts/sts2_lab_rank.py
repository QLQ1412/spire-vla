"""Screenshot proposals and a small action comparator trained on offline demonstrations."""
import argparse,math,json,time
import torch
import torch.nn.functional as F
from torch import nn
from sts2_lab import (LAB,setup,teacher,load_tiny,fuse,split,release,integrate,stream,
                      read,measure,block,save,write,data,endpoints,sha)
from sts2_unified_labels import targets
K=5

@torch.no_grad()
def propose(net,x,q,features=None,*,extra_click=None):
    h,f,d=fuse(net,*(split(net,x,q) if features is None else features))
    b=len(x)
    m=d.reshape(b,1,54,96)
    maxima=m.eq(F.max_pool2d(m,7,1,3))
    idx=d.masked_fill(~maxima.flatten(1),-1e5).topk(K,1).indices
    centre=net.grid[idx]
    dist=((net.grid-centre[:,:,None])*net.scale).square().sum(-1)
    press=d[:,None].masked_fill(dist>6,-1e4).softmax(-1)@net.grid
    ups=release(net,h.repeat_interleave(K,0),f.repeat_interleave(K,0),press.reshape(-1,2))
    end=net.location(ups).reshape(b,K,2)
    xy=torch.cat([press,end],-1)
    prior=d.gather(1,idx)
    prior=prior-prior.max(1,keepdim=True).values
    if extra_click is not None:
        # The online actor may replace its weakest proposal with a learned click.
        # Sample the local visual features at the new point, before ranking.
        point,score=extra_click
        press[:,-1]=point
        xy[:,-1]=point.repeat(1,2)
        prior[:,-1]=score
    local=F.grid_sample(f,xy.reshape(b,K,2,2)*2-1,align_corners=False).permute(0,2,3,1).reshape(b,K,-1)
    # Crop pixel information independent of main-policy saliency.
    a=torch.linspace(-1,1,28,device=x.device)
    yy,xx=torch.meshgrid(a,a,indexing='ij')
    offset=torch.stack([xx*24/384,yy*24/216],-1)
    grid=(press[:,:,None,None]+offset)*2-1
    patches=F.grid_sample(x.permute(0,3,1,2).float(),grid.view(b,K*28,28,2),align_corners=False,padding_mode='border')
    patches=patches.view(b,3,K,28,28).transpose(1,2).round().byte()
    return h,xy,prior,local,patches

def matches(xy,y):
    scale=xy.new_tensor([1920,1080])
    return (((xy-endpoints(y)[:,None]).reshape(len(y),K,2,2)*scale).norm(dim=-1).amax(-1)<=64)

class Judge(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch=nn.Sequential(block(3,16,2),block(16,24,2),block(24,32,2),
            nn.Flatten(),nn.Linear(512,64))
        self.context=nn.Sequential(nn.LayerNorm(160),nn.Linear(160,96))
        self.tokens=nn.Sequential(nn.LayerNorm(96),nn.Linear(96,48))
        self.project=nn.Linear(64+48+4,96)
        self.layer=nn.TransformerEncoderLayer(96,4,192,dropout=.1,activation='gelu',batch_first=True,norm_first=True)
        self.out=nn.Sequential(nn.LayerNorm(96),nn.Linear(96,64),nn.SiLU(),nn.Linear(64,1))
    def forward(self,h,xy,prior,local,pixels):
        v=self.patch(pixels.flatten(0,1).float()/127.5-1).view(len(h),K,-1)
        x=self.project(torch.cat([v,self.tokens(local),xy*2-1],-1))
        z=self.layer(torch.cat([self.context(h)[:,None],x],1))
        return self.out(z[:,1:]).squeeze(-1)

@torch.no_grad()
def build(base,name):
    rows=[]
    for x,q,y in stream(name):
        for a,b,c in zip(x.split(16),q.split(16),y.split(16)):
            t=propose(base,a.cuda(),b.cuda())
            rows.append(tuple(z.cpu() for z in (*t,c)))
    vals=[torch.cat(items).cuda() for items in zip(*rows)]
    mask=matches(vals[1],vals[-1])
    print(name,'first and attainable',mask[:,0].sum().item(),mask.any(1).sum().item(),len(mask),flush=True)
    return vals,mask

class Policy(nn.Module):
    def __init__(self,net,judge,amount):
        super().__init__()
        self.net=net
        self.judge=judge
        self.amount=amount
    @torch.inference_mode()
    def sample(self,x,q=None):
        t=propose(self.net,x,q)
        i=(t[2]+self.amount*self.judge(*t)).argmax(1)
        xy=t[1][torch.arange(len(i)),i]
        return integrate(self.net,t[0],xy,16)

def fit(base,name,epochs,seed):
    start=time.monotonic()
    tr,mask=build(base,'train')
    va,vmask=build(base,'val')
    pts,ids,soft=targets()
    scale=pts.new_tensor([1920,1080])
    close=((pts[:,None]-tr[1][:,:,None,:2])*scale).norm(dim=-1)<=64
    pref=(close.float()*soft[:,None]).sum(-1)
    softlabel=pref/(pref.sum(1,keepdim=True)+1e-7)
    print('teacher support',int((softlabel.sum(1)>0).sum()),flush=True)
    report=dict(base=name,sha=sha(LAB/(name+'.pt')),seed=seed,
        oracle=[int(vmask[:,:k].any(1).sum()) for k in range(1,K+1)],history=[])
    best=-1e8
    for mode in ['match','soft']:
        torch.manual_seed(seed)
        m=Judge().cuda()
        opt=torch.optim.AdamW(m.parameters(),lr=.0007,weight_decay=.015)
        hard=mask.float()/mask.sum(1,keepdim=True).clamp_min(1)
        label=hard if mode=='match' else torch.where(softlabel.sum(1,keepdim=True)>.5,.45*hard+.55*softlabel,hard)
        for ep in range(epochs):
            opt.param_groups[0]['lr']=.0007*(.15+.85*math.cos(math.pi*ep/(2*epochs))**2)
            m.train()
            for ix in torch.randperm(len(mask),device='cuda').split(128):
                logits=m(*(a[ix] for a in tr[:-1]))
                loss=F.cross_entropy(logits,label[ix])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            m.eval()
            with torch.no_grad():
                logit=m(*va[:-1])
                scores=[]
                for amount in [.1,.25,.5,1.,2.]:
                    ix=(va[2]+amount*logit).argmax(1)
                    hits=int(vmask[torch.arange(len(ix)),ix].sum())
                    swaps=int((ix!=0).sum())
                    scores.append((amount,hits,swaps))
                    rank=hits-swaps*.025
                    if rank>best:
                        report['selected']=dict(mode=mode,epoch=ep+1,amount=amount,hits=hits,swaps=swaps)
                        save(LAB/(name+'-rank.pt'),m)
                        best=rank
            print(mode,ep+1,scores,flush=True)
            report['history'].append(dict(mode=mode,epoch=ep+1,scores=scores))
            write(LAB/(name+'-rank.json'),report)
    m.load_state_dict(torch.load(LAB/(name+'-rank.pt'),map_location='cpu',weights_only=True))
    policy=Policy(base,m,report['selected']['amount'])
    report['trajectory_val']=measure(policy,data('val'))[0]
    report['elapsed']=round(time.monotonic()-start,2)
    write(LAB/(name+'-rank.json'),report)
    print(report['selected'],report['trajectory_val'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',default='kd-42')
    p.add_argument('--seed',type=int,default=579)
    p.add_argument('--epochs',type=int,default=9)
    opt=p.parse_args()
    setup()
    fit(load_tiny(teacher(),opt.base),opt.base,opt.epochs,opt.seed)
