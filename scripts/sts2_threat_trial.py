"""Seed-split, in-memory training of small turn outcome models. No live weight writes."""
import copy,json,time
from concurrent.futures import ThreadPoolExecutor
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from sts2_turn_data import cases,image,split
from sts2_threat import Threat,Estimate,annotate,loss_fn,evaluate,ROOT
from sts2_online_env import OUT,write

class Spatial(Estimate):
    def __init__(self):
        super().__init__()
        self.out=nn.Sequential(nn.Linear(280,96),nn.SiLU(),nn.Dropout(.15),nn.Linear(96,25))
    def forward(self,x):
        z=self.vision(x)
        return self.out(torch.cat((F.adaptive_avg_pool2d(z,(2,3)).flatten(1),z.amax((2,3))),1))

def ordered_loss(pred,stats,valid,final):
    """Score the full CDF. No damage reveals only an upper bound on enemy attack."""
    e,b,c=pred
    end,current,added,hp,clean=stats.T
    t=torch.arange(24,device=e.device)[None]
    def score(logits,label,censor=None):
        cdf=logits.softmax(1).cumsum(1)[:,:-1]
        y=t>=label[:,None]
        penalty=(cdf-y.float()).square()
        if censor is not None:penalty=penalty.masked_fill(censor[:,None]&~y,0)
        return penalty.sum(1)
    weight=valid*clean.float()*(1+final.float())
    enemy=(weight*score(e,end+hp,hp==0)).sum()/weight.sum().clamp_min(1)
    return enemy+score(b,current).mean()+score(c[:,0],added).mean()

def prepare(rows):
    with ThreadPoolExecutor(4) as pool:
        x=torch.empty((len(rows),216,384,3),dtype=torch.uint8)
        for i,item in enumerate(pool.map(image,(r['path'] for r in rows))):x[i].copy_(item)
    return dict(image=x.cuda(),stats=annotate([r['path'] for r in rows]),
                **{k:torch.tensor([r[k] for r in rows],device='cuda') for k in ('valid','final','target','xy')})

def online():
    records=[]
    for path in sorted((OUT/'turns').glob('*.npz')):
        with np.load(path,allow_pickle=False) as f:
            row=json.loads(str(f['info']))
            if abs(row['damage'])<100000:records.append((f['image'],row))
    im,rows=zip(*records)
    yes=torch.ones(len(rows),dtype=torch.bool,device='cuda')
    return dict(image=torch.as_tensor(np.stack(im),device='cuda'),valid=yes,final=yes,
                stats=torch.tensor([[r['after'],r['block'],max(0,r['after']-r['block']),r['loss'],int(r['stable'])] for r in rows],device='cuda'),
                target=torch.tensor([[0]*5+[float(r['loss']>0)] for r in rows],device='cuda'),
                xy=torch.tensor([r['xy'] for r in rows],device='cuda'))

def fit(tr,val,seed,spatial,ordered):
    torch.manual_seed(seed)
    net=Threat()
    if spatial:net.enemy,net.shield,net.card=Spatial(),Spatial(),Spatial()
    net.cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0015)
    best=float('inf')
    for epoch in range(18):
        if epoch==13:opt.param_groups[0]['lr']=.0004
        net.train()
        for idx in torch.randperm(len(tr['xy']),device='cuda').split(64):
            x=tr['image'][idx].float()*torch.empty(len(idx),1,1,1,device='cuda').uniform_(.8,1.1)
            dy,dx=torch.randint(-3,4,(2,)).tolist()
            p=tr['xy'][idx]+x.new_tensor([dx/384,dy/216]*2)
            args=(net(x.roll((dy,dx),(1,2)),p[:,None]),tr['stats'][idx],tr['valid'][idx],tr['final'][idx])
            loss=loss_fn(*args)
            if ordered:loss=loss+.35*ordered_loss(*args)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        metrics=evaluate(net,val)['final']
        cost=metrics['bce']+.15*metrics['mae']
        if cost<best:
            best=cost
            chosen=(epoch+1,copy.deepcopy(net.state_dict()),metrics)
    epoch,weights,metrics=chosen
    net.load_state_dict(weights)
    return net,dict(epoch=epoch,val=metrics,cost=best)

def main():
    torch.set_num_threads(2)
    start=time.monotonic()
    if torch.cuda.mem_get_info()[0]<4_000_000_000:raise RuntimeError('Insufficient free GPU memory')
    torch.cuda.set_per_process_memory_fraction(.30)
    rows=list(cases())
    train,val,test=[prepare([r for r in rows if split(r['seed'])==name]) for name in ('train','val','test')]
    live=online()
    print('data',len(rows),len(live['image']),flush=True)
    out=ROOT/'trials'
    out.mkdir(exist_ok=True)
    result={}
    def log(tag,net,info):
        info.update(test=evaluate(net,test)['final'],online=evaluate(net,live)['final'])
        result[tag]=info
        print(tag,info,flush=True)
        write(out/'scores.json',dict(results=result,seconds=time.monotonic()-start,
                                    peak_mb=torch.cuda.max_memory_allocated()/1e6))
    ref=Threat().cuda()
    ref.load_state_dict(torch.load(ROOT/'threat.pt',map_location='cpu',weights_only=True))
    log('existing',ref,dict(val=evaluate(ref,val)['final']))
    for seed in (937,591,403):
        for spatial,ordered in ((False,False),(False,True),(True,False),(True,True)):
            if (OUT/'pause').exists():return
            tag=f'spatial{int(spatial)}-ordered{int(ordered)}-{seed}'
            net,info=fit(train,val,seed,spatial,ordered)
            torch.save(net.cpu().state_dict(),out/(tag+'.pt'))
            log(tag,net.cuda(),info)

if __name__=='__main__':main()
