"""Bounded, read-only follower of the current game session. No commands or game control."""
import sys,time,json,hashlib,os,shutil
from pathlib import Path
import numpy as np
from PIL import Image
from sts2_frame import open_frame

BASE=Path(__file__).resolve().parents[1]
OUT=BASE/'outputs/sts2-selfplay/online-grpo'
ROOT=OUT/'turns'
CAPACITY=768

def parse(e):
    if e.get('stale'):return
    if e.get('room')!='CombatRoom' or e['map'] or e['dead']:return
    parts=e['signature'].split('|')
    head=parts[0].split()
    if len(head)!=8 or not any(x.startswith('NEndTurn') for x in parts):return
    enemies=[x.split(':') for x in parts if x.startswith('enemy:')]
    if not enemies or not all(len(x)==4 and x[3].isdigit() and 0<int(x[3])<100000 for x in enemies):return
    return dict(turn=int(head[5]),energy=int(head[6]),shield=int(head[7]),hp=e['hp'],
        floor=e['floor'],enemies={x[1]+'_'+x[2]:int(x[3]) for x in enemies},
        cards=[x for x in parts if x.startswith('hand:')])

def action(a):
    down=next((t for t in a if t[2]>.5),None)
    return down[:2]+a[-1][:2] if down else None

def transition(a,b,c,drag,end):
    if not a or not b or not c or not drag or not end:return
    if not (a['turn']==b['turn']==c['turn']-1 and a['floor']==b['floor']==c['floor']):return
    if drag[1]-drag[3]<.20 or abs(end[0]-end[2])+abs(end[1]-end[3])>.04:return
    if a['energy']==b['energy'] and a['shield']==b['shield'] and a['enemies']==b['enemies']:return
    if not set(b['enemies']).issubset(a['enemies']):return
    return dict(turn=a['turn'],floor=a['floor'],xy=drag,loss=max(0,b['hp']-c['hp']),
        block=a['shield'],after=b['shield'],spent=a['energy']-b['energy'],
        damage=sum(a['enemies'].values())-sum(b['enemies'].values()),
        stable=set(a['enemies'])==set(c['enemies']) and b['hp']==a['hp'])

def record(folder,i,seed):
    prefix=lambda n:folder/f'{n:07}'
    def read(n,ext):return json.loads(prefix(n).with_suffix(ext).read_bytes())
    if i<2 or not all(prefix(n).with_suffix('.ready').exists() for n in range(i-2,i+1)):return False
    a,b,c=[parse(read(n,'.env')) for n in range(i-2,i+1)]
    if not a or not b or not c:return False
    first,last=[read(n,'.cmd') for n in (i-1,i)]
    if first.get('kind')!='act' or last.get('kind')!='act':return False
    row=transition(a,b,c,action(first['action']),action(last['action']))
    if row is None:return False
    row.update(seed=seed,session=folder.name,command=i-1)
    path=prefix(i-2).with_suffix('.png')
    if not path.exists() and read(i-2,'.env').get('shared'):path=path.with_suffix('.rgb')
    with open_frame(path) as im:
        image=np.array(im.convert('RGB').resize((384,216),Image.Resampling.BILINEAR))
    # Store one example per visually identical action. Hash slots bound disk usage.
    key=(seed,a['floor'],a['turn'],a['energy'],a['shield'],sorted(a['enemies'].items()),a['cards'],[round(x,2) for x in row['xy']])
    slot=int(hashlib.sha256(str(key).encode()).hexdigest(),16)%CAPACITY
    path=ROOT/f'{slot:04}.npz'
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as fp:np.savez_compressed(fp,image=image,info=json.dumps(row))
    os.replace(tmp,path)
    return True

def follow(token):
    if len(token)!=32 or not all(x in '0123456789abcdef' for x in token):raise ValueError(token)
    ROOT.mkdir(exist_ok=True)
    folder=BASE/'data/sts2-validation/online'/token
    last=-1
    added=0
    while not (folder/'done').exists() and not (OUT/'pause').exists():
        status=json.loads((OUT/'live.json').read_bytes())
        if status['session']!=token or time.time()-status['time']>240 or status['phase'] in ('paused','error'):break
        if shutil.disk_usage(OUT).free<21000000000:break
        for path in sorted(folder.glob('*.ready')):
            i=int(path.stem)
            if i<=last:continue
            try:
                if record(folder,i,status.get('seed','')):
                    added+=1
                    print(i,added,flush=True)
            except FileNotFoundError:pass
            last=i
        time.sleep(1.5)
if __name__=='__main__':follow(sys.argv[1])
