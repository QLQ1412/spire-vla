"""Screen-only fallback for the choose-a-card-to-topdeck overlay."""
from functools import lru_cache
import json
import numpy as np
from sts2_ui_cache import UI,DATA,ui_rows,thumbnail,key,atomic

FILE=UI/'topdeck.npz'
SAMPLE='teacher-639332442772843503/1797648921093491200.png'


def unit(x):
    z=x.astype('f').flatten()
    z-=z.mean()
    return z/max(1.,np.linalg.norm(z))


def eye(a):return unit(a[65:79,13:31])
def prompt(a):return unit(a[136:140,105:150])


def build():
    from sts2_decision import decode
    from sts2_execution import resolve
    from sts2_samples import boundaries,require_mouse
    p=DATA/SAMPLE
    if p.parent.name not in {a['image'].split('/')[0] for a in ui_rows('train')}:
        raise ValueError('Reference not from a training seed')
    q=min(f for f in p.parent.glob('*.ack') if f.stem>p.stem)
    require_mouse(p.with_suffix('.ack'),q,boundaries(p.parent))
    lines=p.with_suffix('.state').read_text().splitlines()
    v=decode(json.loads(p.with_suffix('.decision').read_bytes()))
    cmd=resolve(v,lines)
    if v.verb!='SELECT_CARD' or cmd!=p.with_suffix('.cmd').read_text().split()[1]:
        raise ValueError('Not a demonstrated card selection')
    a=thumbnail(p)
    controls=[s.split() for s in lines if s.startswith('card:') and int(s.split()[2])<800]
    patches=[]
    for i,(name,u,v) in enumerate(controls):
        x,y=round(int(u)/7.5),round(int(v)/7.5)
        patches.append(unit(a[y-25:y+22,x-18:x+18]))
        if name==cmd:chosen=i
    # The observed teacher choice wins if visible. Otherwise choose a matched
    # card in the first row. No tactical optimality is assumed for that fallback.
    xs=np.array(sorted({round(int(u)/7.5) for _,u,v in controls}))
    np.savez(FILE,eye=eye(a),prompt=prompt(a),patches=np.stack(patches),choice=chosen,xs=xs)
    bank.cache_clear()


@lru_cache(maxsize=1)
def bank():
    with np.load(FILE,allow_pickle=False) as f:return dict(f)


def match(a):
    b=bank()
    if eye(a)@b['eye']<.95 or prompt(a)@b['prompt']<.90:return
    candidates=[]
    for x in b['xs']:
        for y in range(36,102):
            crop=a[y-25:y+22,x-18:x+18]
            if crop.mean()<38:continue
            scores=b['patches']@unit(crop)
            idx=scores.argmax()
            if scores[idx]>.86:
                candidates.append((int(idx==b['choice']),float(scores[idx]),int(x),y))
    if not candidates:return
    _,_,x,y=max(candidates)
    return np.array([x/256,y/144],dtype='f')


def check():
    results={}
    for name in ['train','val','test']:
        rows=ui_rows(name)
        folder=UI/(name+'-'+key(rows)[:16])
        found=[]
        for i,r in enumerate(rows):
            if i%256==0:imgs=np.load(folder/f'{i:06}.npy',mmap_mode='r')
            if match(imgs[i%256]) is not None:found.append(r['image'])
        results[name]=found
        print(name,len(found))
    import torch
    from sts2_ui_flow import load_ui
    from sts2_mouse_infer import decode,steady_click
    ui,_=load_ui()
    for path in [SAMPLE,'flow-pilot/batch-639333442799734558/9RW2TK46F8A/0458.png']:
        a=thumbnail(DATA/path)
        target=match(a)
        if target is None:raise ValueError('Missed topdeck prompt')
        _,out=ui.predict(torch.from_numpy(a)[None].cuda(),torch.from_numpy(target)[None])
        result=decode(steady_click(out[0].cpu().numpy()),(0,0,1920,1080))
        clicks=[(s['x'],s['y']) for s in result['events'] if s['kind']!='move']
        cards=[list(map(int,line.split()[1:])) for line in (DATA/path).with_suffix('.state').read_text().splitlines()
               if line.startswith('card:') and int(line.split()[2])<800]
        if len(clicks)!=2 or clicks[0]!=clicks[1] or min(np.linalg.norm(np.array(c)-clicks[0]) for c in cards)>32:
            raise ValueError('Missed card')
        print(path,clicks)
        results[path]=clicks
    atomic(UI/'topdeck-check.json',json.dumps(results,indent=2))


if __name__=='__main__':
    build()
    check()
