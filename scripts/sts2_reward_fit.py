"""Offline corrective labels. Inference remains a single screenshot forward pass."""
from sts2_pure_fit import OUT,ROOT,DATA,SEED,read_state
from sts2_unified import data,read,selected,measure,atomic
from sts2_seed_fit import cached
from sts2_unified_cache import prepare,encoder,projection,project
import torch,json,os,numpy as np

def target(points):
    if sum(k.startswith('NPotion:') and xy[1]<80 for k,xy in points.items())!=3:return
    if 'reward:PotionReward' not in points:return
    if 'reward:GoldReward' in points:return points['reward:GoldReward']
    if set(k for k in points if k.startswith('reward:'))-{'reward:PotionReward','reward:CardReward'}:return
    if 'card:WHIRLWIND' in points:return points['card:WHIRLWIND']
    if any(k.startswith('card:') for k in points):return
    return points.get('NProceedButton:ProceedButton')

def fit():
    torch.manual_seed(42)
    torch.set_num_threads(3)
    x,q,y=data('train')
    rows=read('train')
    clicks={}
    for i,r in enumerate(rows):
        seq=r['action']
        if max(abs(a-b) for a,b in zip(next(s for s in seq if s[2]>.5)[:2],seq[-1][:2]))<.01:
            clicks[tuple(round(a*b) for a,b in zip(seq[-1],[1920,1080]))]=i
    def label(point):
        key=min(clicks,key=lambda c:np.linalg.norm(np.subtract(c,point)))
        assert np.linalg.norm(np.subtract(key,point))<12,(key,point)
        return y[clicks[key]]
    samples=[];empty=[]
    for i,r in enumerate(rows):
        p=DATA/r['image']
        if not p.with_suffix('.state').exists():continue
        _,pts=read_state(p)
        xy=target(pts)
        if xy:samples.append((x[i],q[i],label(xy)))
        elif 'reward:PotionReward' in pts and not any(k.startswith('reward:Gold') for k in pts) and sum(k.startswith('NPotion:') and v[1]<80 for k,v in pts.items())<3:
            empty.append((x[i],q[i],y[i]))
    d=DATA/'flow-pilot/batch-639334208632131689'/SEED
    frames=[d/f'{i:04}.png' for i in range(271,279)]
    last=DATA/'flow-pilot/batch-639334248551024069'/SEED
    frames.extend(last/f'{i:04}.png' for i in range(285,294))
    old=sorted(p.with_suffix('.png') for p in d.glob('*.ack') if int(p.stem)<271)
    maps=sorted((DATA/'flow-pilot/batch-639334226164417933'/SEED).glob('*.state'))
    route={r['image']:r for r in map(json.loads,(ROOT/'expansion/train.jsonl').read_bytes().splitlines()) if r['seed']==SEED}
    targets={(DATA/k).with_suffix('.cmd').read_text().split()[1]:v['action'] for k,v in route.items() if (DATA/k).with_suffix('.cmd').read_text().split()[1].startswith('map:')}
    targets['map:1,7']=json.loads((d/'0116.json').read_bytes())['action']
    nav=[(p.with_suffix('.png'),targets[k]) for p in maps for k in read_state(p)[1] if k in targets]
    allframes=frames+old+[p for p,_ in nav]
    cache=OUT/'pilot-replay-v3.pt'
    if not cache.exists():
        qs=[];xs=[]
        enc=encoder('cuda')
        proj=projection()
        for j in range(0,len(allframes),8):
            pairs=[prepare((p,True)) for p in allframes[j:j+8]]
            qs.append(project(enc([v for _,v in pairs]),proj).half().cpu())
            xs.append(torch.from_numpy(np.stack([v for v,_ in pairs])))
        del enc
        torch.save((allframes,torch.cat(xs),torch.cat(qs)),cache)
    paths,rgb,qs=torch.load(cache,weights_only=False,map_location='cuda')
    assert paths==allframes
    live=[(v,z,label(target(read_state(p)[1]))) for p,v,z in zip(frames,rgb,qs)]
    olddata=(rgb[len(frames):-len(nav)],qs[len(frames):-len(nav)],torch.tensor([json.loads(p.with_suffix('.json').read_bytes())['action'] for p in old],device='cuda'))
    mapdata=(rgb[-len(nav):],qs[-len(nav):],torch.tensor([a for _,a in nav],device='cuda'))
    for batch in [olddata,mapdata]:
        batch[2][:,:,2]=(batch[2][:,:,2]>=.5).float()
    stack=lambda ls:tuple(torch.stack(v) for v in zip(*ls))
    full=stack(samples);other=stack(empty);seen=stack(live[:4]+live[8:13]);hold=stack(live[4:8]+live[13:])
    ref=cached()
    aligned=torch.load(OUT/(json.loads((OUT/'selection.json').read_text())['digest']+'.pt'),weights_only=True,map_location='cuda')
    val=data('val')
    net=selected('supervised').eval().requires_grad_(False)
    net.load_state_dict(torch.load(OUT/'model.pt',weights_only=True,map_location='cpu'))
    for m in [net.fuse,net.fine,net.down,net.release,net.query,net.modulate]:m.requires_grad_(True)
    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=.000055)
    best=-1e9
    for step in range(161):
        if step%20==0:
            stats=[measure(net,b)[0] for b in (seen,hold,full,other,ref,aligned,val,olddata,mapdata)]
            hits=[s['hit'] for s in stats]
            print(step,hits,[s['n'] for s in stats],flush=True)
            score=sum(c*h for c,h in zip([0,0,2,1,2,2,1,8,6],hits))
            if hits[:2]==[9,8] and score>best and hits[-1]==len(nav) and not any(s['rejected'] for s in stats):
                torch.save(net.state_dict(),OUT/'reward.tmp')
                os.replace(OUT/'reward.tmp',OUT/'reward.pt')
                atomic(OUT/'reward.json',json.dumps(dict(step=step,stats=stats),indent=2))
                best=score
        parts=[]
        for b,n in [(seen,5),(full,3),(other,4),(ref,3),(aligned,2),(olddata,12),(mapdata,2)]:
            idx=torch.randint(len(b[0]),(n,),device='cuda')
            parts.append([t[idx] for t in b])
        opt.zero_grad(set_to_none=True)
        loss,_=net.loss(*(torch.cat(v) for v in zip(*parts)))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    if best==-1e9:raise RuntimeError('No safe checkpoint')

if __name__=='__main__':fit()
