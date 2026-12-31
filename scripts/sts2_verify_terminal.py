"""Check a complete game trace independently of the batch progress flag."""
from pathlib import Path
import collections,json,sys,hashlib
from PIL import Image
from sts2_mouse_queue import DATA,atomic
from sts2_reaudit import audit
from sts2_samples import boundaries,require_mouse

def check(condition,message):
    if not condition:raise ValueError(message)

def verify(d):
    seed=(d/'started').read_text().strip()
    outcome=(d/'ended').read_text().strip()
    check(outcome in {'death','gameover'},'not a natural terminal')
    check((d/'verify').exists() and not (d/'stalled.png').exists(),'not a verification run')
    run,reason,floor,hp,room,screen,utc=(d/'terminal.txt').read_text().splitlines()
    floor,hp=int(floor),int(hp)
    check((run,reason,screen)==(seed,outcome,'NGameOverScreen'),'inconsistent terminal metadata')
    check((hp<=0)==(outcome=='death'),'inconsistent final HP')
    image=d/'terminal.png'
    with Image.open(image) as im:
        im.load()
        check(im.width>0 and im.height>0 and any(lo!=hi for lo,hi in im.convert('RGB').getextrema()),'empty terminal')
    files=sorted(d.glob('*.ack'),key=lambda f:int(f.with_suffix('.meta').read_text().split()[0]))
    check(bool(files),'no input events')
    states=[p.with_suffix('.state').read_text().splitlines()[0].split() for p in files]
    floors=[int(s[1]) for s in states]
    check(floors[0]==0 and states[0][2]=='MapRoom' and int(states[0][3])>0,'first action is not on a fresh map')
    check(floors==sorted(floors) and floors[-1]<=floor,'invalid floor sequence')
    check(image.stat().st_mtime_ns>=files[-1].stat().st_mtime_ns,'input after terminal')
    report=audit(d)
    following=dict(zip(files,files[1:]+[None]))
    intervals=boundaries(d)
    rows=[json.loads(l) for l in (d/'flow-v2.jsonl').read_bytes().splitlines()]
    for row in rows:
        f=(d/row['image']).with_suffix('.ack')
        require_mouse(f,following[f],intervals)
        check(len(row['action'])==32 and all(len(t)==4 for t in row['action']),'invalid action')
    check(len(rows)==report['accepted']>0,'empty export')
    sources=collections.Counter(json.loads(p.read_bytes())['source'] for p in d.glob('*.execution'))
    evidence=dict(seed=seed,session=d.name,screen=screen,outcome=outcome,terminal_utc=utc,
                  terminal_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),floor=floor,
                  initial_hp=int(states[0][3]),final_hp=hp,room=room,
                  observed_floors=sorted(set(floors)),executions=sources,
                  decisions=len(list(d.glob('*.decision'))),audit=report)
    atomic(d/'verification.json',json.dumps(evidence,indent=2))
    return evidence

if __name__=='__main__':
    print(json.dumps(verify(DATA/sys.argv[1]),indent=2))
