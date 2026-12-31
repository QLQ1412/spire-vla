"""Offline supervision from teacher actions aligned to student screenshots. No live bridge."""
import json,hashlib,os,collections
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
DATA=BASE/'data/sts2-validation'
ROOT=BASE/'outputs/sts2-unified'
SEED='2A2799E7DB2'
OUT=ROOT/'pure-fit'
OUT.mkdir(exist_ok=True)


def read_state(path):
    first,*lines=path.with_suffix('.state').read_text().splitlines()
    points={a[0]:tuple(map(float,a[1:3])) for s in lines if len(a:=s.split())==3}
    return first.split(),points


def key(state,pts):
    names=sorted(k for k in pts if k.startswith(('enemy:','hand:')))
    return tuple(state[i] for i in (1,5,6,7))+tuple(names)


def pairs(seed=SEED,batches=None):
    rows=[r for r in map(json.loads,(ROOT/'expansion/train.jsonl').read_bytes().splitlines()) if r['seed']==seed]
    maps={};map_floors={};combat={};rest=None
    for row in rows:
        path=DATA/row['image']
        _,cmd,*_=path.with_suffix('.cmd').read_text().split()
        st,pts=read_state(path)
        if cmd.startswith('map:'):
            maps[cmd]=row
            map_floors[st[1]]=(row,pts[cmd])
        if cmd=='NRestSiteButton:RestSiteButton':rest=row
        if cmd.startswith(('hand:','NEndTurnButton:')):combat[key(st,pts)]=row
    for d in sorted((DATA/'flow-pilot').glob('batch-*/'+seed)):
        if batches is not None and d.parent.name not in batches:continue
        if not (d/'ended').exists():continue
        for p in sorted(d.glob('*.ack')):
            state,points=read_state(p)
            row=None;action=None
            for k in points.keys() & maps.keys():
                if all(abs(a-b)<8 for a,b in zip(points[k],read_state(DATA/maps[k]['image'])[1][k])):
                    row=maps[k];kind='map'
            visible_map=[(name,xy) for name,xy in points.items() if name.startswith('map:')]
            if row is None and len(visible_map)==1 and state[1] in map_floors:
                # Offline correction for the same floor on a different map lane.
                # Keep the demonstrated gesture, moving its click to the visible node.
                row,origin=map_floors[state[1]]
                target=visible_map[0][1]
                shift=((target[0]-origin[0])/1920,(target[1]-origin[1])/1080)
                raw=row['action']
                first=next((i for i,a in enumerate(raw) if a[2]>=.5),len(raw)-1)
                action=[]
                for i,a in enumerate(raw):
                    weight=min(1,i/max(1,first))
                    action.append([max(0,min(1,a[0]+shift[0]*weight)),
                                   max(0,min(1,a[1]+shift[1]*weight)),a[2],a[3]])
                kind='map_transfer'
            if 'NRestSiteButton:RestSiteButton' in points and int(state[3])<=48:
                row=rest;kind='rest';action=None
            if 'NEndTurnButton:EndTurnButton' in points and any(k.startswith('enemy:') for k in points):
                row=combat.get(key(state,points));kind='combat';action=None
            if row:
                yield dict(image=p.with_suffix('.png').relative_to(DATA).as_posix(),source=row['image'],kind=kind,action=action or row['action'])


def fit():
    import torch,numpy as np
    from sts2_seed_fit import cached
    from sts2_unified_cache import prepare,encoder,project,projection
    from sts2_unified import measure,selected,atomic,data
    torch.manual_seed(42)
    torch.set_num_threads(2)
    rows=list(pairs())
    atomic(OUT/'alignment.json',json.dumps(rows))
    signature=hashlib.sha256(json.dumps(rows).encode()).hexdigest()
    f=OUT/(signature+'.pt')
    if not f.exists():
        enc=encoder('cuda');proj=projection()
        xs=[];qs=[]
        for j in range(0,len(rows),5):
            b=[prepare((r['image'],True)) for r in rows[j:j+5]]
            xs.append(torch.from_numpy(np.stack([x for x,_ in b])))
            qs.append(project(enc([q for _,q in b]),proj).half().cpu())
        torch.save([torch.cat(xs),torch.cat(qs),torch.tensor([r['action'] for r in rows])],f.with_suffix('.tmp'))
        os.replace(f.with_suffix('.tmp'),f)
        del enc
    extra=torch.load(f,weights_only=True,map_location='cuda')
    ref=cached()
    val=data('val')
    replay=data('train')
    x,q,y=[torch.cat([a,b]) for a,b in zip(ref,extra)]
    net=selected('supervised').eval().requires_grad_(False)
    net.load_state_dict(torch.load(ROOT/'seed-fit/model.pt',weights_only=True,map_location='cpu'))
    for m in [net.down,net.release,net.query,net.modulate,net.relational,net.fuse,net.fine,net.global_pool]:
        m.requires_grad_(True)
    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=.000065)
    best=-1e9
    for epoch in range(21):
        if epoch:
            for idx in torch.randperm(len(x),device='cuda').split(16):
                opt.zero_grad(set_to_none=True)
                other=torch.randint(len(replay[0]),(8,),device='cuda')
                loss,_=net.loss(*(torch.cat((a[idx],b[other])) for a,b in zip((x,q,y),replay)))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
        if epoch%4:continue
        a,b,c=[measure(net,ds)[0] for ds in (ref,extra,val)]
        print(epoch,[(s['hit'],s['rejected']) for s in [a,b,c]],flush=True)
        score=a['hit']+2*b['hit']+.25*c['hit']
        if score>best and c['hit']>=362 and not any(s['rejected'] for s in [a,b,c]):
            best=score
            torch.save(net.state_dict(),OUT/'model.tmp')
            os.replace(OUT/'model.tmp',OUT/'model.pt')
            atomic(OUT/'selection.json',json.dumps(dict(epoch=epoch,teacher=a,aligned=b,val=c,digest=signature),indent=2))


if __name__=='__main__':
    import sys
    print(collections.Counter(r['kind'] for r in pairs()),flush=True)
    if '--fit' in sys.argv:fit()
