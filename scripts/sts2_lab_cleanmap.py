"""Only icon interiors carry route preference. Evaluate with independent pilot screenshots."""
from collections import defaultdict,Counter
import torch
import json
from torch import nn
from torch.nn import functional as F
from PIL import Image
from sts2_lab_markers import counts,cut
from sts2_lab_route import setup,LAB,DATA,dataset,prepare,Route,crops,fit,assess,save,write,sha
from sts2_map import selected,Reachable
from sts2_unified_cache import small

def lookup():
    labels={}
    for r in map(json.loads,(LAB.parent/'expansion/train.jsonl').read_bytes().splitlines()):
        f=DATA/r['image']
        cmd=f.with_suffix('.cmd').read_text().split()[1]
        if not cmd.startswith('map:'):continue
        keys=tuple(sorted(l.split()[0] for l in f.with_suffix('.state').read_text().splitlines() if l.startswith('map:')))
        assert cmd in keys
        labels[r['seed'],keys]=cmd
    return labels

def pilot():
    labels=lookup()
    available={k for k,v in labels}
    xs,pts,group,pair,ids=[],[],[],[],[]
    for r in json.loads((LAB/'live-map-audit.json').read_bytes()):
        if max(r['counts'])>=20:continue
        f=DATA/r['image']
        if not f.is_file():continue
        with Image.open(f) as im:x=torch.from_numpy(small(im))
        opts={k:[int(a)/1920,int(b)/1080] for k,a,b in (s.split() for s in f.with_suffix('.state').read_text().splitlines() if s.startswith('map:'))}
        seed=f.parent.name
        key=seed,tuple(sorted(opts))
        i=labels.get(key)
        order=([i] if i else [])+[k for k in opts if k!=i]
        xs.append(x)
        pts.append([opts[k] for k in order]+[[0.,0.]]*(5-len(opts)))
        group.append('transfer' if seed in available else ('unseen' if seed=='7Q4C8TA26XZ' else 'train'))
        pair.append(str(key) if i and len(opts)>1 else '')
        ids.append(str(f.relative_to(DATA)))
    return torch.stack(xs),torch.tensor(pts),group,pair,ids

def thumb(x):
    return F.interpolate(x.permute(0,3,1,2).float(),(144,256),mode='bilinear',antialias=True).permute(0,2,3,1)

def locate(tr,xy):
    torch.manual_seed(274)
    net=Reachable().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    for ep in range(27):
        if ep==20:opt.param_groups[0]['lr']=.00025
        for idx in torch.randperm(len(tr),device='cuda').split(32):
            pts=xy[idx].clone()
            x=tr[idx].clone()
            flip=torch.rand(len(idx),device='cuda')<.5
            x[flip]=x[flip].flip(2)
            active=pts[:,:,0]>0
            pts[flip,:,0]=1-pts[flip,:,0]
            dy=int(torch.randint(-7,8,(1,)).item())
            x=x.roll(dy,1)
            pts[:,:,1]+=dy/144
            dist=((pts[:,:,None]-net.grid)*net.px).square().sum(-1)
            target=((-dist/(2*18**2)).softmax(-1)*active[:,:,None]).sum(1)/active.sum(1,keepdim=True)
            loss=F.cross_entropy(net.scores(x)[0],target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            opt.step()
    return net.eval()

class Navigator(nn.Module):
    def __init__(self):
        super().__init__()
        self.detector=Reachable()
        self.icons=nn.ModuleList([Route() for _ in range(3)])
    def rank(self,x,pts):
        patch=cut((crops(x,pts),None,None),'icon')[0]
        return torch.stack([m(patch) for m in self.icons]).mean(0)
    def forward(self,x,alpha=.65):
        net=self.detector
        score=net.scores(thumb(x))[0]
        maxima=(score==F.max_pool2d(score.view(-1,1,36,64),7,1,3).flatten(1))
        values,idx=score.masked_fill(~maxima,-1e5).topk(5,1)
        center=net.grid[idx]
        dist=((net.grid-center[:,:,None])*net.px).norm(dim=-1)
        loc=score[:,None].masked_fill(dist>52,-1e4).softmax(-1)@net.grid
        choice=(values+alpha*self.rank(x,loc).clamp(-3,3)).masked_fill(values<values[:,:1]-2,-1e4)
        return loc[torch.arange(len(x),device=x.device),choice.argmax(1)]

@torch.no_grad()
def metrics(x,pts,pair,model):
    pred=torch.cat([model(a) for a in x.split(24)])
    err=((pred[:,None]-pts)*pred.new_tensor([1920,1080])).norm(dim=-1)
    err=err.masked_fill(pts[:,:,0]==0,1e5)
    by=defaultdict(list)
    for key,h in zip(pair,(err[:,0]<=52).tolist()):
        if key:by[key].append(int(h))
    scores=[sum(v)/len(v) for v in by.values()]
    return dict(n=len(x),reachable=int((err.amin(1)<=52).sum()),precise=int((err.amin(1)<=32).sum()),
                paired=sum(map(len,by.values())),preference=sum(map(sum,by.values())),groups=len(by),
                macro=sum(scores)/max(len(scores),1))

def run():
    setup()
    x,pts,group,pair,ids=pilot()
    d=dataset('train')
    clean=counts(d).amax(1)<20
    tr=torch.tensor([a=='train' for a in group])
    report=dict(unmarked_teacher=int(clean.sum()),pilot_train=int(tr.sum()),held_pilot=int((~tr).sum()))
    print(report,flush=True)
    nav=Navigator().cuda()
    nav.detector=locate(thumb(torch.cat([x[tr],d['x'][clean]]).cuda()),torch.cat([pts[tr],d['points'][clean]]).cuda())
    data=cut(prepare(d),'icon')
    for i,s in enumerate((42,73,137)):
        nav.icons[i]=fit(data,torch.where(data[1].sum(1)>1)[0],s,False)
    nav.eval()
    file=LAB/'navigator.pt'
    save(file,nav)
    report['sha']=sha(file)
    write(LAB/'nav-split.json',[dict(id=i,split=g,label=k) for i,g,k in zip(ids,group,pair)])
    prev=Navigator().cuda().eval()
    prev.detector=selected()
    prev.icons.load_state_dict(nav.icons.state_dict())
    for name in ['unseen','transfer']:
        m=torch.tensor([g==name for g in group])
        raw=x[m].cuda()
        coords=pts[m].cuda()
        pairing=[p for g,p in zip(group,pair) if g==name]
        report[name]={}
        for k,model in [('old',prev),('clean',nav)]:
            for a in (0.,.65):
                report[name][k+str(a)]=metrics(raw,coords,pairing,lambda z:model(z,a))
        print(name,report[name],flush=True)
    write(LAB/'navigator.json',report)
if __name__=='__main__':run()
