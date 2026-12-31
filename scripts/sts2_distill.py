"""Distill SpireNet action preferences into a screenshot-only drag flow."""
import hashlib,json,os,time
import numpy as np
import torch
from sts2_ground_cache import DATA,BASE,rows_for,atomic,key
from sts2_hand_attention import Attentive,data,validation_data
from sts2_enemy import selected as enemy_head
from sts2_mouse_infer import steady_click,decode
from sts2_spatial_eval import scores

WORK=BASE/'distill'
WORK.mkdir(exist_ok=True)


def distributions(rows):
    # Training-only imports. The teacher is never available to the live model.
    from sts2_decision import decode as teacher,Verb,Table
    from sts2_execution import resolve
    labels=[]
    for r in rows:
        path=DATA/r['image']
        v=json.loads(path.with_suffix('.decision').read_bytes())
        decision=teacher(v)
        cmd=path.with_suffix('.cmd').read_text().split()[1:]
        lines=path.with_suffix('.state').read_text().splitlines()
        if decision.verb!='PLAY_CARD' or resolve(decision,lines)!=' '.join(cmd):
            raise ValueError('Teacher and executed action disagree')
        hand=[int(s.split(':')[1]) for s in lines if s.startswith('hand:')]
        frame=decision.frame
        cards=frame.table(Table.CARDS)
        prob=np.zeros(10,dtype=np.float64)
        for a,p in zip(frame.actions,v['probabilities'],strict=True):
            if a[0]!=Verb.PLAY_CARD:continue
            i=hand.index(int(cards[a[3],2]))
            # A card with several targets should not win by having more actions.
            prob[i]=max(prob[i],p)
        chosen=hand.index(int(cmd[0].split(':')[1]))
        if prob[chosen]<=0 or prob[chosen]!=prob.max():raise ValueError('Inconsistent probabilities')
        prob/=prob.sum()
        prob*=.70
        prob[chosen]+=.30
        labels.append(prob)
    return torch.tensor(np.stack(labels),dtype=torch.float32)


def evaluate(net,val,enemy):
    net.eval()
    rows,x,mask,pred=val
    pred=pred.copy()
    pred[mask]=torch.cat([net.sample(part,enemy=enemy) for part in x.split(48)]).cpu().numpy()
    pred=np.stack([steady_click(a) for a in pred])
    rejected=sum('rejected' in decode(a,[0,0,1920,1080]) for a in pred)
    m=scores(rows,pred)
    return dict(metrics=m,score=m['drag']['both_32px']+m['drag']['both_64px']-rejected,rejected=rejected)


def train(epochs=12):
    torch.set_num_threads(2)
    torch.manual_seed(77)
    x,d=data()
    all_rows=rows_for('train')+rows_for('finish')
    rows=[all_rows[i] for i in d['ids'].tolist()]
    cache=WORK/'soft.pt'
    if not cache.exists():
        dist=distributions(rows)
        torch.save(dict(d=dist,version=key(rows)),WORK/'soft.tmp')
        os.replace(WORK/'soft.tmp',cache)
    soft=torch.load(cache,weights_only=True,map_location='cpu')
    if soft['version']!=key(rows):raise ValueError('Training rows changed')
    dist=soft['d']
    if not torch.equal(dist.argmax(1),d['selected']):raise ValueError('Slot mismatch')
    print('aligned',len(rows),'multi',int(((dist>0).sum(1)>1).sum()),flush=True)
    val=validation_data('val')
    enemy=enemy_head()
    net=Attentive().cuda()
    for k in ('loc','centers','play','basis'):getattr(net,k).copy_(d[k])
    opt=torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.008)
    values={k:d[k].cuda() for k in ('counts','selected','kind','card','enemy','board','y')}
    values['distribution']=dist.cuda()
    history={}
    for ep in range(1,epochs+1):
        ck=WORK/f'epoch-{ep}.pt'
        if ck.exists():
            st=torch.load(ck,map_location='cpu',weights_only=True)
            net.load_state_dict(st['model'])
            opt.load_state_dict(st['optimizer'])
            torch.cuda.set_rng_state(st['rng'])
            history[ep]=st['stats']
            continue
        net.train()
        start=time.monotonic()
        losses=[]
        for g in opt.param_groups:g['lr']=.0008 if ep<=6 else (.0003 if ep<=10 else .00012)
        for idx in torch.randperm(len(x),device='cuda').split(48):
            opt.zero_grad(set_to_none=True)
            loss=net.loss(x[idx],{k:v[idx] for k,v in values.items()})
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        stats=evaluate(net,val,enemy)
        stats['loss']=float(np.mean(losses))
        history[ep]=stats
        print(ep,round(time.monotonic()-start,1),stats['loss'],stats['metrics']['drag']['both_64px'],flush=True)
        torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),rng=torch.cuda.get_rng_state(),
                        stats=stats),WORK/'epoch.tmp')
        os.replace(WORK/'epoch.tmp',ck)
        atomic(WORK/'progress.json',json.dumps(history,indent=2))
    best=max(history,key=lambda i:history[i]['score'])
    digest=hashlib.sha256((WORK/f'epoch-{best}.pt').read_bytes()).hexdigest()
    atomic(WORK/'selection.json',json.dumps(dict(epoch=best,sha256=digest)))
    print('selected',best)


def selected():
    cfg=json.loads((WORK/'selection.json').read_bytes())
    ck=WORK/f"epoch-{cfg['epoch']}.pt"
    if hashlib.sha256(ck.read_bytes()).hexdigest()!=cfg['sha256']:raise ValueError('checkpoint mismatch')
    m=Attentive()
    m.load_state_dict(torch.load(ck,weights_only=True,map_location='cpu')['model'])
    return m.cuda().eval()


if __name__=='__main__':train()
