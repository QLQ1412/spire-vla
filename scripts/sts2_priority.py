"""Training-only teacher target distribution for risky multi-enemy fights."""
import json,os
from collections import Counter
import torch
import torch.nn.functional as F
from sts2_enemy import Enemy,prepare,selected,evaluate,BASE,DATA,rows_for,atomic,key

WORK=BASE/'priority'
WORK.mkdir(exist_ok=True)


def labels(rows,d):
    from sts2_decision import decode,Table,Verb,vocab
    from spire.schema import SeatCol
    target=torch.zeros(len(rows),8)
    weight=torch.ones(len(rows))
    stats=Counter()
    for i,(r,pick) in enumerate(zip(rows,d['chosen'].tolist(),strict=True)):
        if pick<0:continue
        p=DATA/r['image']
        v=json.loads(p.with_suffix('.decision').read_bytes())
        obj=decode(v)
        frame=obj.frame
        lines=p.with_suffix('.state').read_text().splitlines()
        foes=[s.split()[0] for s in lines if s.startswith('enemy:')]
        if obj.verb!='PLAY_CARD' or foes[pick]!=p.with_suffix('.cmd').read_text().split()[-1]:
            raise ValueError('Teacher/target mismatch')
        target[i,pick]=1
        a=frame.table(Table.SEATS)[0]
        low=int(a[SeatCol.HP])<=.65*int(a[SeatCol.MAX_HP])
        weight[i]=1+.5*int(low)
        stats['attack']+=1
        if low:stats['low_health']+=1
        if len(foes)==1:continue
        weight[i]*=2
        stats['multi']+=1
        if low:stats['low_multi']+=1
        prob=torch.zeros(8)
        for action,mass in zip(frame.actions,v['probabilities'],strict=True):
            if action[0]!=Verb.PLAY_CARD or action[3]!=obj.action[3] or action[4]<0:continue
            foe=frame.table(Table.CREATURES)[action[4]]
            suffix=f":{vocab.name('monster',int(foe[3]))}:{int(foe[4])}"
            ids=[j for j,name in enumerate(foes) if name.endswith(suffix)]
            if len(ids)==1:prob[ids[0]]+=mass
        if (prob>0).sum()>1 and prob.argmax()==pick:
            target[i]=target[i]*.55+.45*prob/prob.sum()
            stats['distilled']+=1
    return target,weight,dict(stats)


def objective(net,x,d):
    policy,visible,low=net(x)
    dist=((net.grid[None,None]-d['xy'][:,:,None])*net.px).square().sum(-1)
    heat=(-dist/(2*24**2)).softmax(-1)
    present=d['xy'].abs().sum(-1)>0
    loc=(heat*present[:,:,None]).sum(1)/present.sum(1,keepdim=True)
    weak=(-d['hp'].float()/4).masked_fill(~present,-torch.inf).softmax(-1)
    goal=(d['target'][:,:,None]*heat).sum(1)
    action=F.cross_entropy(policy,goal,reduction='none')
    return (F.cross_entropy(visible,loc)+F.cross_entropy(low,(weak[:,:,None]*heat).sum(1))
            +(action*d['weight']).sum()/(d['chosen']>=0).sum().clamp_min(1))


def main():
    torch.set_num_threads(2)
    torch.manual_seed(210)
    a,b=prepare('train'),prepare('finish')
    rows=[rows_for(n) for n in ('train','finish')]
    rows=[r[i] for r,z in zip(rows,(a,b)) for i in z[1]['ids'].tolist()]
    x=torch.cat([a[0],b[0]])
    d={k:torch.cat([a[1][k],b[1][k]]) for k in a[1]}
    del a,b
    path=WORK/'labels.pt'
    if not path.exists():
        target,weight,stats=labels(rows,d)
        torch.save(dict(target=target,weight=weight,stats=stats,version=key(rows)),WORK/'labels.tmp')
        os.replace(WORK/'labels.tmp',path)
    v=torch.load(path,weights_only=True,map_location='cpu')
    if v['version']!=key(rows):raise ValueError('Source changed')
    print(v['stats'],flush=True)
    d.update(target=v['target'].cuda(),weight=v['weight'].cuda())
    val=prepare('val')
    net=selected()
    runs={0:evaluate(net,val)}
    print('original',runs[0],flush=True)
    opt=torch.optim.AdamW(net.parameters(),lr=.00016,weight_decay=.01)
    for ep in range(1,9):
        ck=WORK/f'epoch-{ep}.pt'
        if ck.exists():
            state=torch.load(ck,map_location='cpu',weights_only=True)
            net.load_state_dict(state['model'])
            opt.load_state_dict(state['opt'])
            torch.cuda.set_rng_state(state['rng'])
            runs[ep]=state['val']
            continue
        net.train()
        if ep==5:opt.param_groups[0]['lr']=.00005
        for i in torch.randperm(len(x),device='cuda').split(64):
            opt.zero_grad(set_to_none=True)
            loss=objective(net,x[i],{k:v[i] for k,v in d.items()})
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            opt.step()
        runs[ep]=evaluate(net,val)
        print(ep,runs[ep],flush=True)
        torch.save(dict(model=net.state_dict(),val=runs[ep],opt=opt.state_dict(),rng=torch.cuda.get_rng_state()),WORK/'epoch.tmp')
        os.replace(WORK/'epoch.tmp',ck)
    best=max(runs,key=lambda i:(runs[i]['multi_hit']+runs[i]['hit'],runs[i]['hit32']))
    atomic(WORK/'selection.json',json.dumps(dict(epoch=best,history=runs,labels=v['stats']),indent=2))
    test=prepare('test')
    print('best',best,flush=True)
    audit=dict(original=evaluate(selected(),test),priority=evaluate(load_model(),test))
    print(audit)
    atomic(WORK/'test.json',json.dumps(audit,indent=2))


def load_model():
    ep=json.loads((WORK/'selection.json').read_bytes())['epoch']
    if not ep:return selected()
    net=Enemy().cuda()
    net.load_state_dict(torch.load(WORK/f'epoch-{ep}.pt',map_location='cpu',weights_only=True)['model'])
    return net.eval()


if __name__=='__main__':main()
