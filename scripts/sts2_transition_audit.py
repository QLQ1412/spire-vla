"""Measure actual observed turn transitions. No input to the game player."""
from pathlib import Path
from collections import Counter,defaultdict
import math,json,hashlib
DATA=Path(__file__).resolve().parents[1]/'data/sts2-validation'
ROOT=DATA.parents[1]/'outputs/sts2-unified/small-lab/turns'
ROOT.mkdir(parents=True,exist_ok=True)
def state(p):
    lines=p.read_text().splitlines()
    _,floor,room,hp,_,turn,energy,block=lines[0].split()[:8]
    enemy={}
    hand=[]
    for row in lines[1:]:
        if row.startswith('enemy:'):
            name,x,y=row.split()
            info=name.split(':')
            if len(info)!=4 or not info[3].isdigit():continue
            enemy[info[1]+'_'+info[2]]=int(info[3])
        if row.startswith('hand:'):
            name,x,y=row.split()
            hand.append((name.split(':')[-1],int(x),int(y)))
    return dict(room=room,floor=int(floor),hp=int(hp),turn=int(turn),energy=int(energy),
        block=int(block),enemy=enemy,hand=hand,end='NEndTurnButton:' in '\n'.join(lines))
def kind(p,first,second):
    r=json.loads(p.with_suffix('.json').read_bytes())
    if 'retrieval' in r or not r.get('action'):return None
    down=next((a for a in r['action'] if a[2]>.5),None)
    if down is None:return None
    up=r['action'][-1]
    xy=down[:2]+up[:2]
    d=math.dist(xy[:2],xy[2:])
    if d<.075 and xy[0]>.8 and xy[1]>.65:return 'end',xy
    if d<.18 or not first['hand']:return None
    dist,k=min((math.dist([xy[0]*1920,xy[1]*1080],[x,y]),name) for name,x,y in first['hand'])
    if dist>72:return None
    return k,xy
def clean(first,second):
    return first['floor']==second['floor'] and first['room']==second['room']=='CombatRoom'
def blocks(folder):
    by=defaultdict(list)
    for p in sorted(folder.glob('*.state')):
        if not p.stem.isdigit():continue
        a=state(p)
        if a['room']=='CombatRoom':by[a['floor']].append((p,a))
    for floor,entries in by.items():
        seen=defaultdict(list)
        for (p,a),(q,b) in zip(entries,entries[1:]):
            if int(p.stem)+1!=int(q.stem) or not clean(a,b) or not a['end'] or not a['enemy']:continue
            if not all(p.with_suffix(s).exists() for s in ('.png','.ack','.json')):continue
            k=kind(p,a,b)
            if not k:continue
            action,xy=k
            progress=any(a[f]!=b[f] for f in ['hand','turn','energy','enemy','block','hp'])
            seen[a['turn']].append(dict(image=str(p.with_suffix('.png').relative_to(DATA)),action=action,xy=xy,
                before=a,after=b,progress=progress,damage=sum(a['enemy'].values())-sum(b['enemy'].values()),
                shield=b['block']-a['block']))
        for turn,steps in seen.items():
            a=steps[0]['before']
            b=steps[-1]['after']
            if not steps or not turn:continue
            if steps[-1]['action']=='end' and b['turn']==turn and not b['end']:
                p=DATA/steps[-1]['image']
                q=p.with_name(f'{int(p.stem)+2:04}.state')
                if q.exists():
                    after=state(q)
                    if clean(a,after) and after['turn']==turn+1:b=after
            loss=max(0,a['hp']-b['hp'])
            won=not b['enemy'] and b['hp']>0 and b['turn'] in (0,turn,turn+1)
            closed=b['turn']==turn+1 or won
            yield dict(seed=folder.name,floor=floor,turn=turn,enemy=list(a['enemy']),loss=loss,won=won,closed=closed,steps=steps)
def extract():
    stats=defaultdict(Counter)
    rows=[]
    for folder in sorted((DATA/'flow-pilot').glob('batch-*/*')):
        if not folder.is_dir():continue
        for t in blocks(folder):
            s=stats[folder.name]
            s['turns']+=1
            s['closed']+=int(t['closed'])
            s['hp_loss']+=int(t['loss']>0)
            s['won']+=int(t['won'])
            for r in t['steps']:
                if r['action']=='end':
                    s['end']+=1
                    s['spare']+=int(r['before']['energy']>0 and len(r['before']['hand'])>0)
                else:
                    s['card']+=1
                    s['stale']+=int(not r['progress'])
            rows.append(t)
    (ROOT/'turns.jsonl').write_text(''.join(json.dumps(t)+'\n' for t in rows))
    for k,v in stats.items():print(k,dict(v))
if __name__=='__main__':extract()
