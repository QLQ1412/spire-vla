"""Learn whether a proposed end turn overlooks a playable card. Train from verified screenshots only."""
import json,os,time
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from sts2_ground_cache import BASE,DATA,rows_for,atomic,folder,key
from sts2_draw_train import extra
from sts2_grounded import conv
from sts2_ground_eval import drags

WORK=BASE/'play'
WORK.mkdir(exist_ok=True)


def dataset(name):
    rows=rows_for(name)
    # Here the teacher gesture is the label. Neither game energy nor hand metadata
    # is supplied to the network. Exclude all clicks except end-turn clicks.
    if name=='train':
        a=rows+rows_for('finish')
        full=[(rows,name),(a[len(rows):],'finish')]
    else:full=[(rows,name)]
    arr=[]
    ordered=[]
    for rs,k in full:
        dest=folder(k,rs)
        if json.loads((dest/'complete.json').read_bytes())['key']!=key(rs):raise ValueError('cache drift')
        for start in range(0,len(rs),256):
            arr.append(np.load(dest/f'{start:06}.npy')[:,:92160].copy())
        ordered.extend(rs)
    xx=torch.from_numpy(np.concatenate(arr)).cuda()
    del arr
    added,z=extra(name)
    xx=torch.cat((xx,z[:,:92160]))
    ordered.extend(added)
    a=np.stack([r['action'] for r in ordered])
    drag=drags(a)
    end=np.linalg.norm(a[:,-1,:2]*[1920,1080]-[1714,891],axis=1)<5
    idx=np.flatnonzero(drag|end)
    rows=[ordered[i] for i in idx]
    free=np.array([int((DATA/r['image']).with_suffix('.state').read_text().split()[6])==0 for r in rows])
    return xx[idx],torch.tensor(drag[idx],device='cuda').float(),torch.tensor(free,device='cuda'),rows


class Play(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(conv([3,16,24,32]),nn.Conv2d(32,32,3,padding=1),nn.SiLU(),
                               nn.AdaptiveMaxPool2d((2,4)),nn.Flatten(),nn.Linear(256,48),nn.SiLU(),nn.Dropout(.1),nn.Linear(48,1))

    def forward(self,x):
        x=x[:,:92160].reshape(-1,64,480,3).permute(0,3,1,2).float()/127.5-1
        return self.net(x).flatten()


@torch.inference_mode()
def report(net,data):
    x,y,free,rows=data
    net.eval()
    probs=torch.cat([net(a).sigmoid() for a in x.split(64)])
    positive=y.bool()
    reports=[]
    for t in [.5,.7,.8,.9,.95,.98,.995]:
        play=probs>=t
        fn=int((~play&positive).sum())
        fp=int((play&~positive).sum())
        reports.append(dict(t=t,fn=fn,fp=fp,n=len(x),end=int((~positive).sum()),free_n=int((free&positive).sum()),
                            free_hit=int((play&positive&free).sum()),score=-(fn+5*fp)))
    return reports


def train():
    torch.manual_seed(482)
    x,y,free,_=dataset('train')
    val=dataset('val')
    print('train',len(x),'zero cost plays',int((free&y.bool()).sum()),'ends',int((y==0).sum()),flush=True)
    net=Play().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    scores={}
    for ep in range(1,9):
        ck=WORK/f'epoch-{ep}.pt'
        if ck.exists():
            state=torch.load(ck,map_location='cpu',weights_only=True)
            net.load_state_dict(state['model'])
            opt.load_state_dict(state['opt'])
            torch.cuda.set_rng_state(state['rng'])
            scores[ep]=state['scores']
            continue
        net.train()
        if ep==6:opt.param_groups[0]['lr']=.00025
        for ids in torch.randperm(len(x),device='cuda').split(64):
            opt.zero_grad(set_to_none=True)
            # Increase supervision on zero-energy plays and legitimate end turns.
            weights=1.+3*free[ids]*y[ids]+2*(1-y[ids])
            logits=net(x[ids])
            loss=F.binary_cross_entropy_with_logits(logits,y[ids],weight=weights)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            opt.step()
        scores[ep]=report(net,val)
        print(ep,max(scores[ep],key=lambda r:r['score']),flush=True)
        torch.save(dict(model=net.state_dict(),opt=opt.state_dict(),rng=torch.cuda.get_rng_state(),
                        scores=scores[ep]),WORK/'epoch.tmp')
        os.replace(WORK/'epoch.tmp',ck)
    _,ep,t=max((item['score'],ep,item['t']) for ep,rs in scores.items() for item in rs)
    atomic(WORK/'selection.json',json.dumps(dict(epoch=ep,threshold=t,history=scores),indent=2))
    test=dataset('test')
    trained,_=selected()
    result=next(r for r in report(trained,test) if r['t']==t)
    print('test',ep,result,flush=True)
    atomic(WORK/'test.json',json.dumps(result,indent=2))


def selected():
    config=json.loads((WORK/'selection.json').read_bytes())
    model=Play()
    model.load_state_dict(torch.load(WORK/f"epoch-{config['epoch']}.pt",weights_only=True,map_location='cpu')['model'])
    return model.eval().cuda(),config['threshold']


if __name__=='__main__':
    torch.set_num_threads(2)
    train()
