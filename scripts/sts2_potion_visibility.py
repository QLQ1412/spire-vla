"""Audit and filter invisible potion menus without overwriting frozen demonstrations."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
from sts2_mouse_queue import DATA,atomic

SUP=DATA.parents[1]/'outputs/sts2-supplement'


def visibility(path,point):
    with Image.open(path) as im:
        w,h=im.size
        x,y=point
        crop=im.crop((round(x-35*w/1920),round(y-20*h/1080),round(x+35*w/1920),round(y+113*h/1080)))
        rgb=np.array(crop.convert('RGB').resize((70,133),Image.Resampling.BILINEAR))
    use=int((rgb[:40].min(-1)>160).sum())
    b=rgb[92:]
    discard=int(((b[:,:,0]>150)&(b[:,:,1]<115)&(b[:,:,2]<115)).sum())
    return dict(light=use,red=discard,visible=use>=240 and discard>=250)


def run(name):
    provenance=list(map(json.loads,(SUP/f'provenance-{name}.jsonl').read_bytes().splitlines()))
    samples=list(map(json.loads,(SUP/f'act1-{name}.jsonl').read_bytes().splitlines()))
    index={r['image']:r for r in samples}
    if len(index)!=len(provenance) or set(index)!={a['image'] for a in provenance}:raise ValueError('Order changed')
    bad=set()
    audit=[]
    for a in provenance:
        if a['cmd']!=['NPotionPopupButton:UseButton']:continue
        p=DATA/a['image']
        with Image.open(p) as im:w,h=im.size
        x,y=index[a['image']]['action'][-1][:2]
        result=visibility(p,(round(w*x),round(h*y)))
        if not result['visible']:bad.add((a['seed'],a['chain']))
        audit.append(dict(image=a['image'],chain=a['chain'],seed=a['seed'],**result))
    keep=[r for r in provenance if (r['seed'],r['chain']) not in bad]
    out=SUP/'visible'
    out.mkdir(exist_ok=True)
    for prefix,rows in [('provenance',keep),('act1',[index[a['image']] for a in keep])]:
        atomic(out/f'{prefix}-{name}.jsonl',''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows))
    report=dict(split=name,before=len(provenance),kept=len(keep),excluded_chains=len(bad),popup_count=len(audit))
    print(report)
    atomic(out/f'audit-{name}.json',json.dumps(dict(**report,details=audit),indent=2))


if __name__=='__main__':
    for name in ('train','val'):run(name)
