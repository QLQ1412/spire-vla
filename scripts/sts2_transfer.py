"""Chronological, cross-seed tests of an action-conditioned return model.

No environment inputs at scoring time. Metrics measure associations with
logged rewards and changes in visual rankings, never simulated wins.
"""
from collections import defaultdict
from statistics import mean
import torch
from torch.nn import functional as F
from sts2_bbm import gestures
from sts2_online_env import OUT, write


def features(f, mode):
    if mode == 'geometry':
        return f[..., -4:]
    if mode == 'source':
        return F.normalize(f[..., :48], dim=-1)
    if mode == 'joint':
        return torch.cat([F.normalize(f[..., :48],dim=-1),
                          F.normalize(f[..., 48:96],dim=-1)],dim=-1)
    raise ValueError(mode)


def centered(f, logp, mode):
    # Conditional on a drag. Keep the click-vs-drag decision unchanged.
    valid = gestures(f) & (logp > -100)
    prob = logp.exp()*valid
    prob = prob / prob.sum(1,keepdim=True).clamp_min(torch.finfo(prob.dtype).tiny)
    x = features(f, mode)
    return (x - (prob[...,None]*x).sum(1,keepdim=True))*valid[...,None], valid


def branch(rows, mode):
    _, f, _, lp, idx = rows
    x, valid = centered(f, lp, mode)
    i = torch.arange(len(idx))
    use = valid[i,idx] & (valid.sum(1)>1)
    if not use.any():return None
    return x[i,idx][use].mean(0)


def observation(d,mode):
    vals = [branch(b,mode) for b in d['branches']]
    if any(v is None for v in vals):return None
    reward = torch.tensor(d['scores'],dtype=torch.float64)
    if not torch.isfinite(reward).all() or reward.std()==0:return None
    x = torch.stack(vals).double()
    return x-x.mean(0), (reward-reward.mean())/reward.std(unbiased=False)


def fit(pairs,reg):
    x,y = (torch.cat(items) for items in zip(*pairs))
    gram = x.T @ x
    scale = gram.trace()/len(gram)
    if not scale>0:return x.new_zeros(x.size(1))
    return torch.linalg.solve(gram+torch.eye(len(gram),dtype=x.dtype)*scale*reg, x.T@y)


def score(pair,weight):
    x,y = pair
    pred = x@weight
    a,b = torch.triu_indices(len(y),len(y),1)
    diff = (pred[a]-pred[b])*(y[a]-y[b])
    valid = y[a]!=y[b]
    return dict(mse=float((pred-y).square().mean()),pairs=int(valid.sum()),
                correct=int((diff>0).sum()),ties=int(((diff==0)&valid).sum()))


def switches(rows,mode,weight):
    _,f,_,lp,_ = rows
    x,valid = centered(f,lp,mode)
    old = lp.argmax(1)
    new = (lp+x@weight.float()).masked_fill(~valid,-torch.inf).argmax(1)
    return int(((old!=new)&valid[torch.arange(len(old)),old]).sum())


def study(data):
    modes = ('geometry','source','joint')
    cache,by_seed = {},defaultdict(list)
    for gid,d in sorted(data.items()):
        if not d.get('seed') or not d.get('greedy') or not all(d['branches']):continue
        if not all(t['reason'] in ('death','map_return','act1_complete') for t in d['trials']):continue
        obs = {m:observation(d,m) for m in modes}
        if any(v is None for v in obs.values()):continue
        cache[gid] = obs
        by_seed[d['seed']].append(gid)
    results = []
    for seed,held in by_seed.items():
        earlier = [v for s,v in by_seed.items() if s!=seed and max(v)<min(held)]
        if len(earlier)<2:continue
        scores,errors_by_seed = {},{}
        for mode in modes:
            for reg in (.1,1.,10.,100.):
                errors = []
                for j,val in enumerate(earlier):
                    w = fit([cache[k][mode] for i,fold in enumerate(earlier) if i!=j for k in fold],reg)
                    errors.append(mean(score(cache[k][mode],w)['mse'] for k in val))
                scores[mode,reg] = mean(errors)
                errors_by_seed[mode,reg] = errors
        mode,reg = min(scores,key=scores.get)
        def evaluate(m,r):
            w = fit([cache[k][m] for fold in earlier for k in fold],r)
            metrics = [score(cache[k][m],w) for k in held]
            return dict(mode=m,reg=r,validation=scores[m,r],mse=mean(a['mse'] for a in metrics),
                        changes=sum(switches(data[k]['greedy'][0],m,w) for k in held),
                        **{q:sum(a[q] for a in metrics) for q in ('pairs','correct','ties')})
        alternatives = {m:evaluate(m,min((r for k,r in scores if k==m),key=lambda r:scores[m,r])) for m in modes}
        # A proposed global correction must beat a zero residual on each
        # validation seed. This diagnostic never changes the online actor.
        stable = max(errors_by_seed[mode,reg])<1
        results.append(dict(seed=seed,train=earlier,held=held,selected=mode,alternatives=alternatives,
                            validation_by_seed=errors_by_seed[mode,reg],stable=stable,
                            beats_null_in_validation=scores[mode,reg]<1))
    return results


def report(data):
    folds=study(data)
    write(OUT/'transfer.json',dict(null_mse=1,folds=folds))
    return folds


if __name__=='__main__':
    from sts2_grpo_ablation import groups
    torch.set_num_threads(1)
    folds = report(groups())
    for fold in folds:print(fold)
