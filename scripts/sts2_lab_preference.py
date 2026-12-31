"""Counterfactual source-target re-ranking, frozen Qwen and Flow Matching."""
from time import perf_counter
import torch,math,json
from torch import nn
import torch.nn.functional as F
from sts2_lab import LAB,setup,teacher,read,stream,write,sha,save,block
from sts2_lab_rank import propose,Judge
from sts2_lab_semantic import semantic,stats,values

class Duel(Judge):
    def __init__(self):
        super().__init__()
        self.out=nn.Sequential(nn.LayerNorm(96),nn.Linear(96,64),nn.SiLU(),nn.Linear(64,3))
    def forward(self,h,xy,prior,local,pixels):
        v=self.patch(pixels.flatten(0,1).float()/127.5-1).view(len(h),xy.shape[1],-1)
        x=self.project(torch.cat([v,self.tokens(local),xy*2-1],-1))
        z=self.layer(torch.cat([self.context(h)[:,None],x],1))
        return self.out(z[:,1:])

def score(v):
    return v[:,:,0]+.35*F.logsigmoid(v[:,:,1])+.35*F.logsigmoid(v[:,:,2])

def eligible(xy):
    return (xy[:,:,1]-xy[:,:,3])>.2

def pick(xy,prior,bonus,scale):
    # Only compare drags when the base policy wants a drag. Never propose a top bar click.
    drag=eligible(xy)&(xy[:,:,3]>.12)&(xy[:,:,1]>.12)
    valid=drag&drag[:,:1]&(prior>=prior[:,:1]-4.)
    return (prior+scale*bonus).masked_fill(~valid,-1e5).argmax(1)

@torch.no_grad()
def dataset(net,name):
    ann=semantic(name)
    vals=[]
    i=0
    for x,q,y in stream(name):
        sel=(ann[i:i+len(x),0,0]>0).cpu()
        for a,b in zip(x[sel].split(16),q[sel].split(16)):
            if not len(a):continue
            vals.append(propose(net,a.cuda(),b.cuda()))
        i+=len(x)
    inp=tuple(map(torch.cat,zip(*vals)))
    ann=ann[ann[:,0,0]>0]
    targets=values(inp[1],ann)
    return inp,targets,ann

def train(model,t,mode,seed):
    torch.manual_seed(seed)
    opt=torch.optim.AdamW(model.parameters(),lr=.0007,weight_decay=.025)
    inp,values,_=t
    legal,exact,equiv,ratio,_=values.unbind(-1)
    norm=lambda a:a/a.sum(1,keepdim=True).clamp_min(1e-6)
    label=norm(exact) if mode=='exact' else .25*norm(exact)+.35*norm(equiv)+.40*norm(ratio)
    for epoch in range(12):
        opt.param_groups[0]['lr']=.0007*(.15+.85*math.cos(math.pi*epoch/24)**2)
        model.train()
        for i in torch.randperm(len(label),device='cuda').split(128):
            pred=model(*(v[i] for v in inp))
            loss=F.cross_entropy(pred[:,:,0],label[i])
            if mode!='exact':
                loss=loss+.28*F.binary_cross_entropy_with_logits(pred[:,:,1],legal[i])
                loss=loss+.22*F.binary_cross_entropy_with_logits(pred[:,:,2],ratio[i])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
    return model.eval()

@torch.no_grad()
def assess(models,t,mode,scales):
    inp,labels,ann=t
    xy=inp[1]
    bonus=[]
    for m in models:
        v=torch.cat([m(*(a[i] for a in inp)) for i in torch.arange(len(xy),device='cuda').split(64)])
        bonus.append(score(v) if mode!='exact' else v[:,:,0])
    output={}
    for scale in scales:
        choice=pick(xy,inp[2],torch.stack(bonus).mean(0),scale)
        pts=xy[torch.arange(len(xy),device=xy.device),choice]
        metrics=stats(pts[:,None],ann)
        metrics['swaps']=int((choice>0).sum())
        output[str(scale)]=metrics
    return output

def run():
    setup()
    t0=perf_counter()
    base=teacher()
    t=dataset(base,'train')
    v=dataset(base,'val')
    report=dict(build=perf_counter()-t0,train=len(t[1]),val={},test={})
    print('prepared',report,flush=True)
    models={}
    for mode in ('exact','paired'):
        nets=[]
        start=perf_counter()
        for s in [618,735,832]:
            torch.manual_seed(s)
            net=train(Duel().cuda(),t,mode,s)
            save(LAB/f'duel-{mode}-{s}.pt',net)
            nets.append(net)
        scores=assess(nets,v,mode,[0.,.2,.5,1.,2.,4.])
        print(mode,[(k,p['drag']['equivalent'],p['drag']['supported'],p['drag']['relative']) for k,p in scores.items()],flush=True)
        report['val'][mode]=dict(scores=scores,seconds=perf_counter()-start)
        models[mode]=nets
    def objective(m):
        r=m['drag']
        return r['equivalent']+.5*r['supported']+r['relative']*r['n']-.02*m['swaps']
    for info in report['val'].values():
        info['scale']=max(info['scores'],key=lambda k:objective(info['scores'][k]))
    report['selected']=max(report['val'],key=lambda k:objective(report['val'][k]['scores'][report['val'][k]['scale']]))
    write(LAB/'duel.json',report)
    del t,v
    torch.cuda.empty_cache()
    test=dataset(base,'test')
    for mode,nets in models.items():
        scale=report['val'][mode]['scale']
        report['test'][mode]=assess(nets,test,mode,[0.,float(scale)])
        print(mode,report['test'][mode],flush=True)
    write(LAB/'duel.json',report)

if __name__=='__main__':run()
