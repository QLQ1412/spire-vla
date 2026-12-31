"""Compare action-aware models against the same screenshot-only baseline."""
import torch,time,json,copy
from torch.nn import functional as F
from sts2_turn_net import Effects
from sts2_transition_audit import ROOT

def dataset(split):
    z=torch.load(ROOT/(split+'.pt'),weights_only=True,map_location='cpu')
    return {k:x.cuda() for k,x in z.items() if torch.is_tensor(x)}

def auc(score,target):
    a=score[target>0]
    b=score[target==0]
    if not len(a) or not len(b):return None
    return float(((a[:,None]>b).float()+.5*(a[:,None]==b)).mean())

@torch.no_grad()
def evaluate(net,d):
    net.eval()
    y=d['target']
    logit=torch.cat([net(x,p[:,None])[:,0] for x,p in zip(d['image'].split(96),d['xy'].split(96))])
    prob=logit.sigmoid()
    result={k:round(auc(prob[:,i],y[:,i]),4) for i,k in enumerate(('damage','block','energy'))}
    for name in ('valid','final'):
        m=d[name]
        result[name]=dict(n=int(m.sum()),positive=int(y[m,5].sum()),auc=round(auc(prob[m,5],y[m,5]),4),
            bce=float(F.binary_cross_entropy_with_logits(logit[m,5],y[m,5])),
            mae_hp=float((prob[m,6]-y[m,6]).abs().mean()*16))
    return result

def train(mode,train,val):
    torch.manual_seed(1831)
    net=Effects(mode).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.02)
    best=1e9
    history=[]
    for epoch in range(14):
        net.train()
        if epoch==10:opt.param_groups[0]['lr']=.0003
        order=torch.randperm(len(train['xy']),device='cuda')
        for i in order.split(96):
            xy=train['xy'][i]
            target=train['target'][i]
            x=train['image'][i]
            shift=torch.randint(-2,3,(2,)).tolist()
            x=x.roll(shift,(1,2)).float()*torch.empty(len(i),1,1,1,device='cuda').uniform_(.83,1.13)
            p=xy+xy.new_tensor([shift[1]/384,shift[0]/216]*2)
            logit=net(x,p[:,None])[:,0]
            valid=train['valid'][i].float()+train['final'][i].float()
            bce=F.binary_cross_entropy_with_logits(logit,target,reduction='none')
            loss=(valid*(bce[:,5]+.4*bce[:,6])).sum()/valid.sum().clamp_min(1.)
            if mode=='joint':loss=loss+bce[:,:5].mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        result=evaluate(net,val)
        history.append(result)
        error=result['valid']['bce']+.5*result['final']['bce']
        if error<best:
            best=error
            state=copy.deepcopy(net.state_dict())
            chosen=epoch
    net.load_state_dict(state)
    torch.save(dict(mode=mode,model=state),ROOT/(mode+'.pt'))
    return net,dict(history=history,epoch=chosen+1,val=history[chosen])

def run():
    torch.set_num_threads(2)
    start=time.monotonic()
    tr,va,te=map(dataset,['train','val','test'])
    report={}
    for mode in ['scene','action','joint']:
        net,obj=train(mode,tr,va)
        obj['test']=evaluate(net,te)
        report[mode]=obj
        print(mode,obj['epoch'],obj['test'],flush=True)
    report['seconds']=time.monotonic()-start
    (ROOT/'metrics.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':run()
