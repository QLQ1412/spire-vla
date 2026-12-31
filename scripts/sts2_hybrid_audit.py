"""Audit the sparse expert on historical student trajectories without running the game."""
import json
from pathlib import Path
from collections import Counter
import torch,numpy as np
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from sts2_hybrid import LAB,DATA,load,small,shrink,write,setup

def extract(p):
    lines=p.read_text().splitlines()
    pts={s.split()[0] for s in lines[1:]}
    with Image.open(p.with_suffix('.png')) as im:x=small(im)
    return x,pts

@torch.inference_mode()
def audit(version='context'):
    setup()
    specialist=load(LAB/(version+'.hybrid.pt')).special
    report={}
    for file in ['lab-v1','continuous-v1']:
        s=json.loads((LAB.parents[1]/'sts2-selfplay'/file/'journal.json').read_bytes())
        for g in s.get('owned',s['games']):
            report[g['batch']]=g['seed']
    for d in (DATA/'flow-pilot').glob('batch-*/65FBALR39W2'):report[d.parent.name]=d.name
    seen=Counter()
    expected=Counter()
    correct=Counter()
    conflicts=[]
    for folder,seed in report.items():
        d=DATA/'flow-pilot'/folder/seed
        if not (d/'ended').is_file():continue
        paths=[f for f in sorted(d.glob('*.state')) if f.with_suffix('.png').is_file()]
        last=None
        with ThreadPoolExecutor(4) as pool:
            for i in range(0,len(paths),64):
                part=paths[i:i+64]
                src=list(pool.map(extract,part))
                x=shrink(torch.tensor(np.stack([a[0] for a in src]),device='cuda'))
                prev=x.roll(1,0)
                if last is None:prev[0].zero_()
                else:prev[0]=last
                last=x[-1].clone()
                cls=specialist(torch.cat([x,prev],-1)).argmax(1).tolist()
                for p,c,(_,pts) in zip(part,cls,src):
                    ok={1:any(k.endswith('I_CAN_TAKE_THEM.options.FIGHT') for k in pts),
                        2:'NConfirmButton:SelectModeConfirmButton' in pts,3:'NProceedButton:ProceedButton' in pts,
                        4:any(k.startswith('map:') for k in pts)}
                    seen[c]+=1
                    for k,v in ok.items():
                        if v:expected[k]+=1
                    if c and ok[c]:correct[c]+=1
                    elif c:conflicts.append((folder,p.stem,c))
        print(folder,len(paths),seen,correct,flush=True)
    result=dict(seen=seen,corresponding_control=correct,control_present=expected,conflicts=conflicts)
    write(LAB/(version+'-audit.json'),result)
    print('mismatches',len(conflicts),conflicts[:5],flush=True)
if __name__=='__main__':audit()
