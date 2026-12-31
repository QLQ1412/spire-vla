"""Audit counterfactual proposals only. Key names never enter the deployed model."""
import torch,json,numpy as np
from sts2_hybrid import LAB,DATA,load,setup,split,shrink,propose,integrate,decode,steady_click,write
from sts2_combat_grpo import vision

@torch.inference_mode()
def run():
    setup()
    policy=load(LAB/'calibrated.hybrid.pt')
    inputs=vision()
    report={}
    for batch,r in json.loads((LAB/'recurrence.json').read_bytes())['pilot'].items():
        steps=r['triggered']['6']
        if not steps:continue
        d=next((DATA/'flow-pilot'/batch).glob('*/'),None)
        if not d:continue
        fs=[p for p in sorted(d.glob('*.state')) if p.with_suffix('.json').is_file()]
        probes=[]
        for j in steps[:2]:
            p=fs[j]
            pts=[(k,np.array([int(a),int(b)])) for k,a,b in (s.split() for s in p.read_text().splitlines()[1:] if len(s.split())==3)]
            def closest(v):
                dist,key=min((np.linalg.norm(c-v),k) for k,c in pts)
                return key if dist<77 else '-'
            x,q=inputs(p.with_suffix('.png'))
            prev,_=inputs(fs[j-1].with_suffix('.png'))
            h,xy,prior,_,_=propose(policy.base,x,q)
            y,_,kind=policy.step(x,q,shrink(prev))
            paths=integrate(policy.base,h.expand(5,-1),xy[0],16)
            scores=[]
            for a in torch.cat([y,paths]).cpu().numpy():
                t=decode(steady_click(a),(0,0,1920,1080))
                if 'rejected' in t:scores.append('invalid');continue
                down=next([e['x'],e['y']] for e in t['events'] if e['kind']=='down')
                up=[t['events'][-1][k] for k in ['x','y']]
                scores.append([closest(down),down,closest(up),up])
            probes.append(dict(frame=p.stem,branch=int(kind),logits=prior[0].tolist(),picks=scores))
            print(batch[-6:],p.stem,int(kind),[round(v,1) for v in prior[0].tolist()],[s[0][:23] for s in scores],flush=True)
        report[batch]=probes
        write(LAB/'choices.json',report)
if __name__=='__main__':run()
