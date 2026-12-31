"""Can a card-appearance expert generalize from selected cards to every card in hand?"""
import torch,json,math
from torch import nn
from torch.nn import functional as F
from collections import defaultdict,Counter
from sts2_lab import LAB,setup,read,stream,teacher,endpoints,split,fuse,release,block,write,save,sha,integrate
from sts2_unified_cache import DATA
from sts2_unified_labels import targets

class Aim(nn.Module):
    def __init__(self):
        super().__init__()
        self.card=nn.Sequential(block(3,16),block(16,24,2),block(24,32,2),block(32,40,2),
            nn.AdaptiveAvgPool2d((3,3)),nn.Flatten(),nn.Dropout(.12),nn.Linear(360,48),nn.SiLU(),nn.Linear(48,1))
    def forward(self,z):return self.card(z.float()/127.5-1).flatten()

def windows(x,p):
    a=torch.linspace(-1,1,32,device=x.device)
    yy,xx=torch.meshgrid(a,a,indexing='ij')
    dx=torch.stack([xx*77/1920,(yy*113-38)/1080],-1)
    return F.grid_sample(x.permute(0,3,1,2).float(),(p[:,None,None]+dx)*2-1,align_corners=False,
                         padding_mode='border').round().byte()

def mapping():
    labels=defaultdict(set)
    for r in read('train'):
        cmd=(DATA/r['image']).with_suffix('.cmd').read_text().split()[1:]
        if cmd[0].startswith('hand:'):
            labels[cmd[0].split(':')[-1]].add(int(cmd[1].startswith('enemy:')))
    return {k:next(iter(v)) for k,v in labels.items() if len(v)==1}

def cards():
    labels=mapping()
    pts,ids,_=targets()
    vocab=torch.load(LAB.parent/'aux-v1.pt',map_location='cpu',weights_only=True)['vocab']
    t=torch.full_like(ids,-1)
    for k,v in labels.items():t[ids==vocab[k]]=v
    rows=[]
    i=0
    for x,q,y in stream('train'):
        n=len(x)
        xy=endpoints(y.cuda())
        a,b=torch.where(t[i:i+n]>=0)
        p=pts[i+a,b]
        chosen=((p-xy[a,:2])*p.new_tensor([1920,1080])).norm(dim=1)<62
        rows.append((windows(x.cuda()[a],p),t[i+a,b].float(),chosen))
        i+=n
    return tuple(map(torch.cat,zip(*rows))),labels

def fit(train,mode):
    torch.manual_seed(498)
    x,t,sel=train
    net=Aim().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    pool=torch.where(sel)[0] if mode=='chosen' else torch.arange(len(sel),device='cuda')
    for i in range(950):
        if i==740:opt.param_groups[0]['lr']=.0004
        idx=pool[torch.randint(len(pool),(128,),device='cuda')]
        z=x[idx].float()
        dy,dx=torch.randint(-2,3,(2,)).tolist()
        z=z.roll((dy,dx),(2,3))*torch.empty(128,1,1,1,device='cuda').uniform_(.8,1.2)+torch.randn_like(z)*3
        loss=F.binary_cross_entropy_with_logits(net(z),t[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return net.eval()

@torch.inference_mode()
def views(name,base,labels):
    rows=read(name)
    idx=[]
    targets=[]
    unknown=[]
    cards=[]
    for i,row in enumerate(rows):
        cmd=(DATA/row['image']).with_suffix('.cmd').read_text().split()[1:]
        if not cmd[0].startswith('hand:'):continue
        idx.append(i)
        targets.append(int(cmd[1].startswith('enemy:')))
        cards.append(cmd[0].split(':')[-1])
        unknown.append(cards[-1] not in labels)
    x,q,y=map(torch.cat,zip(*stream(name)))
    x,q,y=[a[idx].cuda() for a in (x,q,y)]
    strips=[]
    preds=[]
    for a,b,c in zip(x.split(18),q.split(18),y.split(18)):
        goal=endpoints(c)
        h,f,d=fuse(base,*split(base,a,b))
        press=goal[:,:2]
        up=release(base,h,f,press)
        basepos=base.location(up)
        strips.append(windows(a,press))
        preds.append([goal[:,2:],basepos,up])
    goal,basepos,up=map(torch.cat,zip(*preds))
    return torch.cat(strips),torch.tensor(targets,device='cuda'),torch.tensor(unknown,device='cuda'),goal,basepos,up

@torch.inference_mode()
def report(net,data,base):
    x,y,unknown,goal,pos,up=data
    pred=torch.cat([net(a) for a in x.split(128)])
    target=(pred>0).long()
    px=x.new_tensor([1920,1080],dtype=torch.float)
    # Estimate untargeted release position from training gradients, fixed across held splits.
    center=base.aim_center
    directed=((pos-center)*px).norm(dim=1)>88
    ok=((pos-goal)*px).norm(dim=1)<=64
    zone=((base.grid-center)*px).norm(dim=1)<=88
    out=dict(n=len(x),novel=int(unknown.sum()),baseline=int(ok.sum()),baseline_type=int((directed==y).sum()),
           type=int((target==y).sum()),novel_type=int(((target==y)&unknown).sum()),thresholds={})
    for thresh in [0.,1.5,3.,5.,7.]:
        use=(target!=directed)&(pred.abs()>thresh)
        mask=(target[:,None]==zone[None])&use[:,None]
        candidate=base.location(up.masked_fill(mask,-1e4))
        hit=((candidate-goal)*px).norm(dim=1)<=64
        out['thresholds'][str(thresh)]=dict(any=int(use.sum()),saved=int((hit&~ok).sum()),lost=int((ok&~hit).sum()),hit=int(hit.sum()))
    return out

def run():
    setup()
    train,labels=cards()
    print('num',len(train[0]),int(train[2].sum()),len(labels),flush=True)
    report_data=dict(available=len(train[0]),chosen=int(train[2].sum()),types=labels)
    base=teacher()
    locs=[]
    for r in read('train'):
        end=r['action'][-1][:2]
        if .43<end[0]<.52 and .40<end[1]<.50:locs.append(end)
    base.aim_center=torch.tensor(locs,device='cuda').median(0).values
    report_data['center']=base.aim_center.tolist()
    val=views('val',base,labels)
    models={}
    for mode in ('chosen','whole'):
        m=fit(train,mode)
        models[mode]=m
        rec=report(m,val,base)
        report_data[mode]=dict(val=rec)
        print(mode,rec,flush=True)
        save(LAB/('aim-'+mode+'.pt'),m)
    mode,cutoff=max(((k,t) for k in models for t in report_data[k]['val']['thresholds']),
                    key=lambda it:(report_data[it[0]]['val']['thresholds'][it[1]]['hit'],float(it[1])))
    report_data['selected']=[mode,cutoff]
    write(LAB/'aim.json',report_data)
    del val
    test=views('test',base,labels)
    for k,m in models.items():
        r=report(m,test,base)
        print(k,r['n'],r['baseline'],r['baseline_type'],r['type'],r['novel'],r['novel_type'],cutoff,r['thresholds'][cutoff],flush=True)
        r['thresholds']={cutoff:r['thresholds'][cutoff]}
        report_data[k]['test']=r
    write(LAB/'aim.json',report_data)
if __name__=='__main__':run()
