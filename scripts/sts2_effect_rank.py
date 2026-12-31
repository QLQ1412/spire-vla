"""Learn tradeoffs from existing play examples, keeping action generation frozen."""
import json,torch
from torch import nn
from torch.nn import functional as F
from sts2_lab import LAB,teacher,stream
from sts2_lab_rank import propose
from sts2_lab_semantic import semantic,values
from sts2_risk_select import TRIALS,load
from sts2_threat_rank import models,inputs
from sts2_online_env import write

@torch.no_grad()
def prepare(name,nets,eff):
    ann=semantic(name)
    base=teacher() if name=='train' else None
    if base is None:
        data=torch.load(LAB/'bbm'/(name+'.pt'),weights_only=True,map_location='cpu')['data']
    rows=[]
    offset=0
    for batch,q,_ in stream(name):
        for j in range(0,len(batch),24):
            x=batch[j:j+24].cuda()
            end=offset+len(x)
            if base is not None:
                _,xy,p,_,_=propose(base,x,q[j:j+24].cuda())
                f=xy*2-1
            else:
                _,f,p,d=[z.cuda() for z in map(torch.cat,zip(*(data[i] for i in range(offset,end))))]
                xy=(f[:,:,-4:]+1)/2
                p=p+d
            labels=ann[offset:end]
            hand=(labels[:,0,0]>0)&((labels[:,:,4]*(labels[:,:,1]-labels[:,:,3]).abs()).sum(1)>.1)
            y=values(xy,labels)
            drag=(xy[:,:,1]>.67)&(xy[:,:,1]-xy[:,:,3]>.2)&(xy[:,:,3]>.12)&(p>-5.5)
            # Feed predicted effects of all five candidates; no state data at inference.
            risk,hp,damage,shield=inputs(nets[0],eff,x,f)
            risks=[risk]
            losses=[hp]
            for net in nets[1:]:
                r,l=net.estimate(net(x,xy))
                risks.append(r)
                losses.append(l)
            b=eff(x,xy).sigmoid()
            risk=torch.stack(risks)
            loss=torch.stack(losses)
            feat=torch.cat([xy,b,torch.stack([risk.mean(0),risk.std(0),loss.mean(0)/10,
                loss.std(0)/5,shield/10,damage/20],-1)],-1)
            rows.append((feat,p,drag,y,hand))
            offset=end
    assert offset==len(ann)
    return tuple(map(torch.cat,zip(*rows)))

class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(34,32),nn.SiLU(),nn.Dropout(.12),
                               nn.Linear(32,16),nn.SiLU(),nn.Linear(16,1))
    def forward(self,x,valid):
        ctx=(x*valid[:,:,None]).sum(1,keepdim=True)/valid.sum(1,keepdim=True).clamp_min(1)[:,:,None]
        z=torch.cat([x,x-ctx],-1)
        return self.net(z).squeeze(-1)

def fit(train,seed):
    torch.manual_seed(seed)
    net=Gate().cuda()
    x,p,mask,y,hand=train
    label=y[:,:,2]+.25*y[:,:,3]
    label=label*mask
    use=hand&(mask.sum(1)>1)&(label.sum(1)>0)
    idx=use.nonzero().flatten()
    print('fit',len(idx),flush=True)
    opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.03)
    for epoch in range(16):
        for i in idx[torch.randperm(len(idx),device='cuda')].split(96):
            score=p[i]+net(x[i],mask[i])
            loss=F.cross_entropy(score.masked_fill(~mask[i],-1e4),F.normalize(label[i],p=1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return net.eval()

@torch.no_grad()
def assess(nets,data,weight):
    x,p,mask,y,hand=data
    old=p.argmax(1)
    ids=torch.arange(len(x),device=x.device)
    score=torch.stack([m(x,mask) for m in nets]).mean(0)
    delta=score-score[ids,old,None]
    delta=(weight*delta).clamp(-1.,1.).masked_fill(~mask|~mask[ids,old,None],0)
    new=(p+delta).argmax(1)
    a=y[ids,old]
    b=y[ids,new]
    return dict(weight=weight,n=int(hand.sum()),correct=int(b[hand,2].sum()),valid=int(b[hand,0].sum()),
                fixed=int(((b[:,2]>a[:,2])&hand).sum()),harmed=int(((b[:,2]<a[:,2])&hand).sum()),
                changed=int(((old!=new)&hand).sum()),outside=int(((old!=new)&~hand).sum()))

def main():
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.25)
    members=json.loads((TRIALS/'selection.json').read_bytes())['members']
    nets=[load(name,'cuda') for name in members]
    _,eff=models()
    train=prepare('train',nets,eff)
    gates=[fit(train,k) for k in (123,456,789)]
    val=prepare('val',nets,eff)
    rows=[assess(gates,val,w) for w in (0,.125,.25,.5,1.,2.)]
    best=max(rows,key=lambda r:(r['correct']+2*r['valid']-r['outside'],-r['changed']))
    print('validation',best,flush=True)
    test=prepare('test',nets,eff)
    result=dict(validation=rows,selected=best,baseline=assess(gates,test,0),test=assess(gates,test,best['weight']))
    write(TRIALS/'effects.json',result)
    torch.save([m.cpu().state_dict() for m in gates],TRIALS/'effects.pt')
    print(result['baseline'],result['test'])
if __name__=='__main__':main()
