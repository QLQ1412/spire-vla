"""Offline kernel ridge regression on actual intervention outcomes.

Fit differences, not absolute scores. Reverse a gesture pair and the prediction
changes sign. No behavior probabilities, seeds, or health inputs at inference.
"""
import torch
import torch.nn.functional as F
from collections import Counter
from sts2_bbm import gestures
from sts2_online_env import OUT,write
from sts2_online_policy import Delta,LAB,sha
from sts2_unified_cache import read
from sts2_unified import endpoints


def evidence(folder):
    unique={}
    for path in folder.glob('*.pt'):
        row=torch.load(path,map_location='cpu',weights_only=True)
        if row['outcome'] not in ('better','worse') or row['control']==row['alternative']:continue
        if abs(row['hp_gain'])<3 and all(row['survived']):continue
        if not all(gestures(row['candidates'])[0,[row['control'],row['alternative']]]):continue
        unique[row['group'],row.get('node') or 0]=row
    return [unique[i] for i in sorted(unique)]


class Preference:
    def __init__(self,rows,context=True):
        self.context=context
        self.h=F.normalize(torch.cat([r['visual'] for r in rows]))
        f=torch.cat([r['candidates'] for r in rows])
        self.a,self.b=(F.normalize(torch.stack([f[i,r[k],:96] for i,r in enumerate(rows)]))
                       for k in ('control','alternative'))
        kernel=self.kernel(self.h,self.b)-self.kernel(self.h,self.a)
        target=torch.tensor([1. if r['outcome']=='better' else -1. for r in rows])
        freq=Counter(r['seed'] for r in rows)
        penalty=torch.tensor([freq[r['seed']]*(.12 if r['verified_twice'] else .35) for r in rows])
        self.weight=torch.linalg.solve(kernel+penalty.diag(),target)

    def kernel(self,h,z):
        sim=lambda keys:torch.exp(5*(z@keys.T-1))
        action=sim(self.b)-sim(self.a)
        if self.context:action=action*torch.exp(3*(h@self.h.T-1))
        return action

    def __call__(self,h,f):
        k=f.shape[1]
        key=F.normalize(h).repeat_interleave(k,0)
        local=F.normalize(f[:,:,:96].reshape(-1,96))
        return (self.kernel(key,local)@self.weight).view(len(h),k)


def held_out(rows,context,chronological):
    traces=[]
    for record in rows:
        train=[r for r in rows if r['seed']!=record['seed'] and
               (not chronological or r['group']<record['group'])]
        if not train:continue
        k=Preference(train,context)
        z=k(record['visual'],record['candidates'])[0]
        diff=float(z[record['alternative']]-z[record['control']])
        traces.append(dict(group=record['group'],seed=record['seed'],prediction=diff,
            actual=record['hp_gain'],right=diff*(1 if record['outcome']=='better' else -1)>0))
    return dict(n=len(traces),correct=sum(t['right'] for t in traces),rows=traces)


@torch.no_grad()
def replay(predictor,model,split):
    cache=torch.load(LAB/'bbm'/(split+'.pt'),map_location='cpu',weights_only=True)
    if cache['manifest']!=sha(LAB.parent/f'act1-{split}.jsonl'):raise ValueError('Cache mismatch')
    data=cache['data']
    ids=[i for i,r in data.items() if r is not None]
    h,f,p,_=map(torch.cat,zip(*(data[i] for i in ids)))
    z=p+model(h,f)
    idx=torch.arange(len(ids))
    a=z.argmax(1)
    valid=gestures(f)&(p>-100)
    ok=valid&valid[idx,a,None]
    bias=predictor(h,f)
    bias=(bias-bias[idx,a,None]).masked_fill(~ok,0)
    archive=read(split)
    y=endpoints(torch.tensor([archive[i]['action'] for i in ids]))
    err=(((f[:,:,-4:]+1)/2-y[:,None]).view(len(ids),-1,2,2)*torch.tensor([1920,1080]))
    hit=err.norm(dim=-1).amax(-1)<=64
    before=hit[idx,a]
    result={}
    for scale in (1,2,4):
        b=(z+scale*bias).argmax(1)
        after=hit[idx,b]
        result[str(scale)]=dict(changes=int((a!=b).sum()),gains=int((~before&after).sum()),
                                losses=int((before&~after).sum()),click_changes=int(((a!=b)&~valid[idx,a]).sum()))
    return dict(frames=len(a),baseline=int(before.sum()),scales=result)


def audit(live):
    rows=evidence(OUT/'paired-drags')
    result=dict(groups=len(rows),seeds=len(set(r['seed'] for r in rows)))
    if not rows:return result
    model=Delta()
    model.load_state_dict(live['head'])
    result['always_alternative']=sum(r['outcome']=='better' for r in rows)
    for context in (True,False):
        item=dict(leave_seed_out=held_out(rows,context,False),past_only=held_out(rows,context,True))
        predictor=Preference(rows,context)
        for split in ('val','test'):
            if (LAB/'bbm'/(split+'.pt')).exists():item[split]=replay(predictor,model,split)
        result['context' if context else 'local']=item
    write(OUT/'paired-rank.json',result)
    return result


if __name__=='__main__':
    torch.set_num_threads(1)
    print(audit(torch.load(OUT/'state.pt',map_location='cpu',weights_only=True)))
