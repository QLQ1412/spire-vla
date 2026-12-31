"""Bounded mixed replay, with offline correction and fixed validation reference."""
from collections import Counter
from pathlib import Path
import argparse,copy,hashlib,json,math,os
import numpy as np
import torch
from sts2_final_fit import (OUT,ROOT,DATA,EXTRA,checked,sha,take,join,configure,optimize,
    measure,selected,atomic,blend,save,cached,data,SEEDS,rare)
from sts2_pure_fit import pairs,read_state
from sts2_mouse_infer import decode
from sts2_unified_cache import prepare,encoder,projection,project

def pressed(action):
    return np.array(next(a[:2] for a in action if a[2]>=.5))*[1920,1080]

def transfer(row,point):
    action=np.array(row['action'])
    step=int((action[:,2]>=.5).argmax())
    step=max(1,step)
    shift=(point-pressed(action))/[1920,1080]
    action[:,:2]=(action[:,:2]+np.minimum(1,np.arange(len(action))/step)[:,None]*shift).clip(0,1)
    return action.tolist()

def labels(seed,batches,teachers):
    keep={p.name for p in batches}
    corrections=[]
    for r in pairs(seed,keep):
        if r['image'].split('/')[1] not in keep:continue
        path=DATA/r['image']
        if not path.is_file():continue
        _,points=read_state(path)
        if r['kind']=='combat':
            cmd=(DATA/r['source']).with_suffix('.cmd').read_text().split()[1:]
            if not all(k in points for k in cmd):continue
            if np.linalg.norm(pressed(r['action'])-points[cmd[0]])>40:continue
            if len(cmd)>1 and np.linalg.norm(np.array(r['action'][-1][:2])*[1920,1080]-points[cmd[1]])>40:continue
        if 'rejected' not in decode(r['action'],(0,0,1920,1080)):corrections.append(r)
    clicks={}
    for t in teachers:
        k=(DATA/t['image']).with_suffix('.cmd').read_text().split()[1]
        if k.startswith(('reward:','NProceedButton:')):clicks[k]=t
    for batch in batches:
        if not (batch/'done').exists():continue
        seen=set()
        for p in sorted((batch/seed).glob('*.ack')):
            st,pts=read_state(p)
            if 'reward:PotionReward' not in pts or sum(k.startswith('NPotion:') and v[1]<80 for k,v in pts.items())!=3:continue
            if any(k.startswith(('map:','card:','enemy:','NCardRewardAlternativeButton:')) for k in pts):continue
            actual=json.loads(p.with_suffix('.json').read_bytes()).get('action')
            if not actual or not any(a[2]>=.5 for a in actual):continue
            if np.linalg.norm(pressed(actual)-pts['reward:PotionReward'])>40:continue
            choices=[k for k in ('reward:GoldReward','reward:RelicReward','reward:CardReward','NProceedButton:ProceedButton') if k in pts and k in clicks]
            if not choices:continue
            key=choices[0]
            signature=(st[1],key,pts[key])
            if signature in seen:continue
            seen.add(signature)
            row=clicks[key]
            a=transfer(row,pts[key])
            if 'rejected' not in decode(a,(0,0,1920,1080)):
                corrections.append(dict(image=p.with_suffix('.png').relative_to(DATA).as_posix(),source=row['image'],kind='full_potion',action=a))
    return corrections

def encode(rows,folder):
    if not rows:return None
    parts=[]
    enc=None
    for name in sorted({r['image'].split('/')[1] for r in rows}):
        group=[r for r in rows if r['image'].split('/')[1]==name]
        sig=hashlib.sha256(json.dumps(group,sort_keys=True).encode()).hexdigest()
        file=folder/(name+'.pt')
        if file.exists():
            saved=torch.load(file,map_location='cpu',weights_only=True)
            if saved['signature']==sig:
                parts.append(saved['values'])
                continue
        if enc is None:
            enc=encoder('cuda')
            proj=projection()
        chunks=[]
        for i in range(0,len(group),6):
            chunk=group[i:i+6]
            items=[prepare((r['image'],True)) for r in chunk]
            chunks.append((torch.from_numpy(np.stack([x for x,_ in items])),
                project(enc([im for _,im in items]),proj).half().cpu(),torch.tensor([r['action'] for r in chunk])))
        values=join(*chunks)
        torch.save(dict(signature=sig,values=values),file.with_suffix('.tmp'))
        os.replace(file.with_suffix('.tmp'),file)
        parts.append(values)
    return tuple(t.cuda() for t in join(*parts))

def train(batch,start,out,replay,seed,initial=False):
    torch.set_num_threads(3)
    rng=42 if initial else int(batch.name.split('-')[-1])%(2**31)
    torch.manual_seed(rng)
    checked()
    out.mkdir(parents=True,exist_ok=True)
    batch=batch.resolve()
    batches=[p.resolve() for p in [*replay,batch] if (p/seed/'ended').is_file() and
             (p/seed/'ended').read_text().strip() in ('unchanged','limit','gameover','visual_timeout','rejected')]
    if batch not in batches:raise ValueError('Not a completed model trial')
    teachers=[r for r in map(json.loads,EXTRA.read_bytes().splitlines()) if r['seed']==seed]
    last=sorted((batch/seed).glob('*.state'))[-1]
    floor=int(read_state(last)[0][1])
    rows=sorted(labels(seed,batches,teachers),key=lambda r:r['image'])
    atomic(out/'alignment.json',json.dumps(rows))
    cache=out.parent/'feature-window'
    cache.mkdir(exist_ok=True)
    for p in cache.glob('batch-*.pt'):
        if p.stem not in {b.name for b in batches}:p.unlink()
    live=encode(rows,cache)
    print('corrections',len(rows),Counter(r['kind'] for r in rows),flush=True)
    teacher=cached(seed)
    cross=join(*(cached(s) for s in SEEDS if s!=seed))
    main=data('train')
    val=data('val')
    full=take(main,torch.tensor(rare()['full'],device='cuda'))
    # A different hand is never assigned the teacher gesture. Replay actual
    # same-floor teacher screenshots for encounters with no exact supervision.
    ids=[i for i,r in enumerate(teachers) if int(read_state(DATA/r['image'])[0][1])==floor]
    focus=take(teacher,torch.tensor(ids,device='cuda')) if ids else teacher
    cases=[i for i,r in enumerate(rows) if r['kind']=='full_potion' and
           (initial or r['image'].split('/')[1]==batch.name)]
    guard=None if initial else torch.load(OUT/'inventory-case.pt',map_location='cuda',weights_only=True)
    critical=take(live,torch.tensor(cases,device='cuda')) if cases else None
    net=selected('supervised')
    net.load_state_dict(torch.load(start,map_location='cpu',weights_only=True))
    avg=copy.deepcopy(net).requires_grad_(False)
    params,opt=configure(net,.00003)
    anchor=copy.deepcopy(avg)
    if critical:
        net.requires_grad_(False)
        for layer in (net.down,net.modulate,net.fine):layer.requires_grad_(True)
        params=[p for p in net.parameters() if p.requires_grad]
        opt=torch.optim.AdamW(params,lr=.00005,weight_decay=0)
    report=dict(seed=seed,rng=rng,start=str(start),start_sha256=sha(start),batch=batch.name,
        aligned=len(rows),kinds=Counter(r['kind'] for r in rows),floor=floor,
        aligned_on_floor=sum(int(read_state(DATA/r['image'])[0][1])==floor for r in rows),
        teacher_on_floor=len(ids),selected=None,history=[])
    reference=json.loads((OUT/('winner.json' if initial else 'final.json')).read_bytes())['selected']['val']['hit']
    def metrics(model):
        return {k:measure(model,ds)[0] for k,ds in [('val',val),('recent',live),('target',teacher),
            ('inventory',critical),('guard',guard),('rare',full),('floor',focus)] if ds is not None}
    before=metrics(net)
    report['before']=before
    def sample(ds,n):
        return take(ds,torch.randint(len(ds[0]),(n,),device='cuda'))
    best=None
    for i in range(1,193 if critical else 97):
        # Most samples stay drawn from broad replay, limiting drift on the last game.
        parts=[sample(main,32),sample(teacher,4),sample(cross,4),sample(focus,3)]
        parts.append(sample(live if live else teacher,3))
        parts.append(sample(critical if critical else full,2))
        opt.param_groups[0]['lr']=.00003*(.3+.7*math.cos(math.pi*i/192)**2)
        x,q,y=join(*parts)
        opt.zero_grad(set_to_none=True)
        if critical:
            # Penalize moving the old policy on replay, and teach the corrected press.
            opt.param_groups[0]['lr']=.00005 if i<=96 else .000015
            with torch.no_grad():
                ref=anchor.visual(x[:43],q[:43])[1].softmax(1)
            logits=net.visual(x,q)[1]
            kl=torch.nn.functional.kl_div(logits[:43].log_softmax(1),ref,reduction='batchmean')
            xy=y[43:,-1,:2].clone()
            xy[:3]=y[43:46][torch.arange(3),y[43:46,:,2].argmax(1),:2]
            target=(-.5*((xy[:,None]-net.grid)*net.scale/.8).square().sum(-1)).softmax(1)
            ce=torch.nn.functional.cross_entropy(logits[43:],target,reduction='none')
            loss=ce[-2:].mean()+.03*ce[:3].mean()+25*kl
        else:
            with torch.no_grad():
                ref=anchor.visual(x[:32],q[:32])[1].softmax(1)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss,_=net.loss(x,q,y)
            logits=net.visual(x[:32],q[:32])[1]
            loss=loss+1.5*torch.nn.functional.kl_div(logits.log_softmax(1),ref,reduction='batchmean')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        blend(avg,net,.12)
        if i%16 or (critical and i<80):continue
        m=metrics(avg)
        report['history'].append(dict(step=i,**m))
        print(i,{k:v['hit'] for k,v in m.items()},flush=True)
        delta={k:v['hit']-before[k]['hit'] for k,v in m.items()}
        if any(v['rejected'] for v in m.values()):continue
        if m['val']['hit']<max(reference-3,before['val']['hit']-3) or m['val']['click_hit']<208:continue
        if delta['target']< -3 or delta.get('recent',0)<0 or delta.get('inventory',0)<0:continue
        if critical and m['inventory']['hit']<len(cases):continue
        if guard and m['guard']['hit']<len(guard[0]):continue
        if max(delta.get('recent',0),delta['floor'],delta.get('inventory',0))<=0:continue
        rank=2*delta['val']+delta.get('recent',0)+delta['floor']+.25*delta['target']+.25*delta['rare']
        if best is None or rank>best:
            save(out/'candidate.pt',avg)
            report['selected']=i
            best=rank
    if best is not None:report['candidate_sha256']=sha(out/'candidate.pt')
    atomic(out/'result.json',json.dumps(report,indent=2))
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('batch','start','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--replay-batch',type=Path,action='append',default=[])
    p.add_argument('--seed',choices=SEEDS,required=True)
    p.add_argument('--initial',action='store_true')
    a=p.parse_args()
    print('selected',train(a.batch,a.start,a.out,a.replay_batch,a.seed,a.initial)['selected'])
