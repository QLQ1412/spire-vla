"""Chronological replay of small cross-combat preference models. Offline only."""
from itertools import combinations
import torch
from torch.nn import functional as F
from sts2_bbm import directed,gestures
from sts2_grpo_ablation import groups
from sts2_online_env import OUT,write
from sts2_online_rank import unpack
from sts2_visual_margin import first_choice

def pairs(data):
    """One direction per pair, no reverse duplicates, no pairs across encounters."""
    branches=unpack(data['branches'])
    rows=[]
    for i,j in combinations(range(len(branches)),2):
        diff=data['scores'][i]-data['scores'][j]
        if abs(diff)<1:continue
        hit=first_choice(branches[i],branches[j])
        if not hit:continue
        t,b=hit
        if any(F.cosine_similarity(x[0],y[0]).item()<.98 for x,y in
               zip(branches[i][:t+1],branches[j][:t+1])):continue
        h,f,_,lp,a=branches[i][t]
        win,lose=(int(a),b) if diff>0 else (b,int(a))
        rows.append((h[0],f[0],win,lose,1.3*(lp[0,win]-lp[0,lose])))
    return rows

def features(f,kind):
    if kind=='target':return directed(f).float().unsqueeze(-1)
    local=F.normalize(f[...,:96],dim=-1)
    if kind in ('appearance','interaction'):return local
    raise ValueError(kind)

def fit(rows,weights,kind):
    h=F.normalize(torch.stack([r[0] for r in rows]))
    dif=torch.stack([features(f[w],kind)-features(f[l],kind) for _,f,w,l,_ in rows])
    gram=dif@dif.T
    if kind=='interaction':gram*=h@h.T
    # Each group contributes at most one unit of evidence.
    dual=torch.linalg.solve(gram+torch.diag(1/torch.tensor(weights)),torch.ones(len(rows)))
    def predict(ctx,f):
        sim=features(f,kind)@dif.T
        if kind=='interaction':sim*=F.normalize(ctx,dim=-1)@h.T
        return sim@dual
    return predict

@torch.no_grad()
def evaluate(data):
    history,weights=[],[]
    results=[]
    for group,d in sorted(data.items()):
        if not any(t['returned'] for t in d['trials']):continue
        rows=pairs(d)
        if not rows:continue
        if history:
            for kind in ('target','appearance','interaction'):
                score=fit(history,weights,kind)
                for h,f,w,l,margin in rows:
                    y=score(h,f)
                    results.append(dict(group=group,kind=kind,prior=float(margin),gain=float(y[w]-y[l])))
        history.extend(rows)
        weights.extend([1./len(rows)]*len(rows))
    summary={}
    for kind in ('target','appearance','interaction'):
        subset=[r for r in results if r['kind']==kind]
        stats=dict(groups=len({r['group'] for r in subset}),comparisons=len(subset),
                   aligned=sum(r['gain']>0 for r in subset),ties=sum(r['gain']==0 for r in subset),
                   original=sum(r['prior']>0 for r in subset),
                   adjusted=sum(r['prior']+r['gain']>0 for r in subset),
                   recovered=sum(r['prior']<0<r['prior']+r['gain'] for r in subset),
                   lost=sum(r['prior']>0>r['prior']+r['gain'] for r in subset))
        summary[kind]=stats
        print(kind,stats)
    return dict(summary=summary,rows=results)

if __name__=='__main__':
    torch.set_num_threads(1)
    write(OUT/'transfer-rank.json',evaluate(groups()))
