"""Only uses recorded screenshots and environment outcomes during training."""
import json,time,torch
from torch.nn import functional as F
from sts2_rest_data import ROOT,DATA
from sts2_recovery_net import RecoveryNet

TRAIN_SEEDS={'2A2799E7DB2','9RW2TK46F8A'}
def read(split):
    obj=torch.load(ROOT/(split+'.pt'),map_location='cpu',weights_only=True)
    return {k:x.cuda() if isinstance(x,torch.Tensor) else x for k,x in obj.items()}

def samples(d):
    # Retain only executed mouse clicks followed by a measured gain in the same room.
    active=[]
    positives=[]
    for i,path in enumerate(d['paths']):
        f=DATA/path
        if f.parent.name not in TRAIN_SEEDS:continue
        active.append(i)
        p=f.with_suffix('.json')
        nxt=f.with_name(f'{int(f.stem)+1:04}.state')
        if not nxt.exists() or not p.exists() or not f.with_suffix('.ack').exists():continue
        if not d['meta'][i,1]:continue
        a=f.with_suffix('.state').read_text().split()
        b=nxt.read_text().split()
        if a[1:3]!=b[1:3] or int(b[3])<=int(a[3]):continue
        row=json.loads(p.read_bytes())
        if 'retrieval' in row:continue
        xy=row['action'][-1][:2]
        positives.append((i,xy))
    return active,positives

def augment(x):
    gains=torch.empty(len(x),1,1,1,device=x.device).uniform_(.7,1.16)
    return (x.float()*gains+torch.randn_like(x.float())*2).clamp(0,255)

def ids(n,k):return torch.randint(n,(k,),device='cuda')

def train(net,d,pilot,extra,epochs=640,version='v1'):
    train,positive=samples(pilot)
    index,xy=zip(*positive)
    pos=pilot['x'][list(index)]
    target=torch.tensor(xy,device='cuda')
    neg=d['x'][~d['meta'][:,1].bool()]
    hard=torch.cat([pilot['x'][train][~pilot['meta'][train,1].bool()],
                    d['x'][(d['meta'][:,2]==1)&(d['meta'][:,1]==0)]])
    hud=torch.cat([d['hud'],extra['hud']])
    hp=torch.cat([d['meta'][:,0],extra['hp']])
    valid=hp>0
    hud,hp=hud[valid],hp[valid]
    # Soft utility prior for an 80-HP character. A proxy to validate by closed-loop play.
    y=((60.-hp)/16.).clamp(0,1)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    print('train',len(pos),len(neg),len(hard),len(hp),flush=True)
    for step in range(epochs):
        net.train()
        if step==int(.80*epochs):opt.param_groups[0]['lr']=.0004
        a=ids(len(pos),12)
        batch=torch.cat([pos[a],neg[ids(len(neg),20)],hard[ids(len(hard),8)]])
        dy,dx=torch.randint(-4,5,(2,)).tolist()
        # Capture timing during room transitions varies. Brightness and gamma
        # change independently of which mouse target is available.
        z=batch.roll((dy,dx),(1,2))
        if version=='v2':
            gamma=torch.empty(len(z),1,1,1,device=z.device).uniform_(.68,1.28)
            scale=torch.empty_like(gamma).uniform_(.55,3.3)
            z=((z.float()/255.).pow(gamma)*scale*255).clamp(0,255)
        z=augment(z)
        loc=target[a]+target.new_tensor([dx/128,dy/72])
        _,points,logit,scene=net.locate(z)
        peak=logit.amax(1)
        dist=((net.grid[None]-loc[:,None])*loc.new_tensor([32,18])).norm(dim=-1)
        weight=(-dist.square()*1.7).softmax(1)
        spatial=F.cross_entropy(logit[:len(a)],weight)+F.softplus(3-peak[:len(a)]).mean()+F.softplus(peak[len(a):]+4).mean()
        i=ids(len(hud),64)
        raw=augment(hud[i])
        dy,dx=torch.randint(-1,2,(2,)).tolist()
        pred=net.value(raw.roll((dy,dx),(1,2)))
        loss=spatial+F.binary_cross_entropy_with_logits(pred,y[i])+F.softplus(4-scene[:len(a)]).mean()+F.softplus(scene[len(a):]+4).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    return dict(positives=len(pos),negative=len(neg),hard_negative=len(hard),hud=len(hud))

@torch.no_grad()
def evaluate(net,data,split):
    net.eval()
    ids=list(range(len(data['x'])))
    if split=='pilot':ids=[i for i,p in enumerate(data['paths']) if (DATA/p).parent.name not in TRAIN_SEEDS]
    x,hud,t=[data[k][ids] for k in ['x','hud','meta']]
    hp=t[:,0]
    active=t[:,1].bool()
    score,xy,_,_=map(torch.cat,zip(*(net.locate(a) for a in x.split(128))))
    value=torch.cat([net.value(a) for a in hud.split(128)]).sigmoid()
    ready=score>2
    accepted=ready&(value>.65)
    # Localization labels are used here only to measure error.
    hit=torch.zeros_like(ready)
    for i in torch.where(active)[0].tolist():
        f=DATA/data['paths'][ids[i]]
        coords=[s.split()[1:3] for s in f.with_suffix('.state').read_text().splitlines() if s.startswith('NRestSiteButton:')]
        target=torch.tensor([int(v) for v in coords[0]],device=xy.device)
        hit[i]=(target-xy[i]*xy.new_tensor([1920,1080])).norm()<55
    low=(hp>0)&(hp<=44)
    high=hp>=60
    def n(m):return int(m.sum())
    return dict(n=len(x),active=n(active),located=n(ready&active&hit),false_location=n(ready&~active),
        accepted=n(accepted),low_active=n(active&low),rescued=n(accepted&active&low&hit),
        bad=n(accepted&(~active|~hit|high)),low=n(low),pred_low=n(low&(value>.65)),
        high=n(high),pred_high=n(high&(value<=.65)),min_positive_score=float(score[active].min()) if active.any() else None,
        max_negative_score=float(score[~active].max()))

def run(version='v1'):
    start=time.monotonic()
    torch.set_num_threads(2)
    torch.manual_seed(1742)
    net=RecoveryNet().cuda()
    tr,pilot,extra=map(read,('train','pilot','extra'))
    report=train(net,tr,pilot,extra,version=version)
    net.eval()
    torch.save(dict(model=net.state_dict(),meta=report),ROOT/f'recovery-{version}.pt')
    for name,data in [('train',tr),('val',read('val')),('test',read('test')),('pilot',pilot)]:
        report[name]=evaluate(net,data,name)
        print(name,report[name],flush=True)
    report['seconds']=time.monotonic()-start
    (ROOT/f'metrics-{version}.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--version',choices=('v1','v2'),default='v1')
    run(parser.parse_args().version)
