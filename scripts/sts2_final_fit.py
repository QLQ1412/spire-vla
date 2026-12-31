"""Compare fixed-budget replay schedules on audited data. Lock before held-out scoring."""
import copy,json,math,os,time
import numpy as np
import torch
from sts2_final_data import OUT,EXTRA,sha,ROOT,DATA,read,atomic
from sts2_seed_fit import cached
from sts2_unified import selected,data,measure
from sts2_pure_fit import read_state

SEEDS=('AAEE3592132','D13B67C1AF1','2A2799E7DB2')
MODES=('uniform','mixed','priority')
STEPS=368

def join(*sets):
    return tuple(torch.cat(parts) for parts in zip(*sets,strict=True))

def take(ds,idx):
    return tuple(x[idx] for x in ds)

def save(path,net):
    tmp=path.with_suffix('.tmp')
    torch.save(net.state_dict(),tmp)
    os.replace(tmp,path)

def checked():
    audit=json.loads((OUT/'audit.json').read_bytes())
    if audit['manifest']!=sha(ROOT/'manifest.json') or audit['expansion_hash']!=sha(EXTRA):
        raise ValueError('Re-audit changed dataset')
    for name in ('train','val','test','expansion'):
        a=audit[name]
        if any(a[k] for k in ('invalid','shared_seeds','overlaps','duplicate')):
            raise ValueError(('Unclean split',name))

def rare():
    path=OUT/'rare.json'
    if path.exists():
        obj=json.loads(path.read_bytes())
        if obj['manifest']==sha(ROOT/'manifest.json'):return obj
    boss=[];full=[]
    for i,r in enumerate(map(json.loads,(ROOT/'audit-train.jsonl').read_bytes().splitlines())):
        p=DATA/r['image']
        if r['kind']=='drag':
            if r['floor']==17:boss.append(i)
            continue
        cmd=p.with_suffix('.cmd').read_text().split()[1]
        if cmd not in ('reward:CardReward','NProceedButton:ProceedButton','reward:RelicReward','reward:GoldReward'):continue
        _,pts=read_state(p)
        if 'reward:PotionReward' in pts and sum(k.startswith('NPotion:') and v[1]<80 for k,v in pts.items())==3:
            full.append(i)
    obj=dict(boss=boss,full=full,manifest=sha(ROOT/'manifest.json'))
    atomic(path,json.dumps(obj))
    return obj

def configure(net,lr):
    net.eval().requires_grad_(False)
    for m in (net.down,net.release,net.query,net.modulate,net.relational,net.fuse,net.fine,net.global_pool,net.correct):
        m.requires_grad_(True)
    params=[p for p in net.parameters() if p.requires_grad]
    return params,torch.optim.AdamW(params,lr=lr,weight_decay=.008)

def optimize(net,opt,params,batch):
    opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        loss,flow=net.loss(*batch)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
    opt.step()
    return loss.detach(),flow.detach()

@torch.no_grad()
def blend(avg,net,rate):
    torch._foreach_lerp_(list(avg.parameters()),list(net.parameters()),rate)

def schedule(n,steps):
    return torch.cat([torch.randperm(n,device='cuda') for _ in range(math.ceil(steps/n))])[:steps]

def compare():
    checked()
    torch.manual_seed(42)
    torch.set_num_threads(3)
    main=data('train')
    extra=join(*(cached(seed) for seed in SEEDS))
    val=data('val')
    groups=rare()
    print('group sizes',[(k,len(groups[k])) for k in ('boss','full')],flush=True)
    boss,full=[torch.tensor(groups[k],device='cuda') for k in ('boss','full')]
    core=selected('supervised')
    baseline=copy.deepcopy(core)
    baseline.load_state_dict(torch.load(ROOT/'pure-fit/reward.pt',map_location='cpu',weights_only=True))
    log=dict(steps=STEPS,random_seed=42,batch=48,base=json.loads((ROOT/'supervised/selection.json').read_bytes())['sha256'],history=[])
    def record(model,mode,step,seconds=0):
        v=measure(model,val)[0]
        t=measure(model,extra)[0]
        potion=measure(model,take(main,full))[0]
        item=dict(mode=mode,step=step,seconds=round(seconds,2),val=v,extra_train=t,full_train=potion)
        print(mode,step,'val',v['hit'],v['drag_hit'],'invalid',v['rejected'],'train',t['hit'],potion['hit'],'sec',item['seconds'],flush=True)
        log['history'].append(item)
        atomic(OUT/'progress.json',json.dumps(log,indent=2))
        return item
    record(baseline,'reward',0)
    record(core,'supervised',0)
    best=None
    for mode in MODES:
        torch.manual_seed(42)
        net=copy.deepcopy(core)
        avg=copy.deepcopy(net).requires_grad_(False)
        params,opt=configure(net,.000065)
        n,ne=len(main[0]),len(extra[0])
        a=schedule(n,STEPS*32).view(STEPS,32)
        b=schedule(ne,STEPS*16).view(STEPS,16)
        perm=schedule(n+ne,STEPS*48).view(STEPS,48).cpu()
        t0=time.monotonic()
        for i in range(STEPS):
            if mode=='uniform':
                ids=perm[i]
                batch=join(take(main,ids[ids<n].cuda()),take(extra,(ids[ids>=n]-n).cuda()))
            elif mode=='mixed':
                batch=join(take(main,a[i]),take(extra,b[i]))
            else:
                hard=torch.cat([boss[torch.randint(len(boss),(3,),device='cuda')],full[torch.randint(len(full),(1,),device='cuda')]])
                batch=join(take(main,torch.cat([a[i],hard])),take(extra,b[i,:12]))
            opt.param_groups[0]['lr']=.000065*(.2+.8*math.cos(math.pi*i/(2*STEPS))**2)
            optimize(net,opt,params,batch)
            blend(avg,net,.05)
            if (i+1)%92:continue
            item=record(avg,mode,i+1,time.monotonic()-t0)
            v=item['val']
            # Optimize validation endpoint hits, then drag hits. Training accuracy only diagnoses fit.
            if v['rejected'] or v['click_hit']<208:continue
            rank=(v['hit'],v['drag_hit'],v['hit32'])
            if best is None or rank>best[0]:
                best=(rank,item)
                save(OUT/'selected.pt',avg)
    if not best:raise RuntimeError('No eligible model')
    log['selected']=best[1]
    log['sha256']=sha(OUT/'selected.pt')
    atomic(OUT/'selection.json',json.dumps(log,indent=2))
    print('selected',best[1]['mode'],best[1]['step'],best[0],flush=True)

if __name__=='__main__':
    compare()
