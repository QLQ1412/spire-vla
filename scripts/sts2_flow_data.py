"""Package motion targets only. Each policy input is one RGB screenshot."""
from sts2_mouse_queue import atomic
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image
DATA=Path(__file__).resolve().parents[1]/'data'/'sts2-validation'

def sequence(events):
    # Uniform sampling with the exact button edges retained.
    times=np.array([p[0] for p in events])
    if not np.all(np.diff(times)>=0): raise ValueError('clock order')
    down,up=[p[0] for p in events if p[4] in ('down','up')]
    if not 0<down<up: raise ValueError('invalid press')
    grid=np.linspace(0,up,32)
    grid[np.argmin(abs(grid[1:-1]-down))+1]=down
    grid.sort()
    points=np.stack([np.interp(grid,times,[p[i] for p in events]) for i in (1,2)],1)
    pressed=((grid>=down)&(grid<up)).astype(float)
    dt=np.diff(grid,prepend=0)/1000
    return np.column_stack((points,pressed,dt)).round(7).tolist()

def package(d):
    samples=[]
    for row in map(json.loads,(d/'mouse.jsonl').read_bytes().splitlines()):
        action=sequence(row['events'])
        with Image.open(d/row['image']) as im:
            if list(im.size)!=row['viewport']: raise ValueError('resolution mismatch')
        samples.append(dict(image=row['image'],action=action))
    out=d/'flow.jsonl'
    atomic(out,''.join(json.dumps(s)+'\n' for s in samples))
    print(d.name,len(samples),'targets [32,4]')

if __name__=='__main__':
    package(DATA/sys.argv[1] if len(sys.argv)>1 else max(DATA.glob('teacher-6*')))
