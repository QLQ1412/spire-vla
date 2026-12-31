"""Delayed supervision from an earlier battle, evaluated before the next update."""
import torch
from torch.nn import functional as F
from sts2_online_env import OUT,read,write
from sts2_card_cost import load_cost
from sts2_visual_effects import examples


def unpack_cost(rows):
    x=torch.stack([r['f'][0,r['idx'],:96] for r in rows])
    y=torch.tensor([r['spent'] for r in rows]).clamp(0,2)
    return x,y


class Residual:
    """Correct a frozen model with held-out residuals, using no game constants.

    The bandwidth is the median distance of the training observations. Choose
    the penalty by exact leave-one-out squared error, including no correction.
    """
    def __init__(self, x, error):
        if len(x)!=len(error) or not len(x):raise ValueError('Empty or misaligned training set')
        self.x=F.normalize(x.double())
        d=(1-self.x@self.x.T).clamp_min(0)
        off=d[~torch.eye(len(x),dtype=torch.bool)]
        self.scale=off.median() if len(off) else 0
        self.weights=torch.zeros_like(error,dtype=torch.float64)
        self.penalty=None
        if self.scale<=torch.finfo(d.dtype).eps:return
        gram=(-d/self.scale).exp()
        best=error.double().square().mean()
        for reg in torch.logspace(-4,2,13,dtype=d.dtype):
            inv=torch.linalg.inv(gram+reg*torch.eye(len(x),dtype=d.dtype))
            weights=inv@error.double()
            loss=(weights/inv.diagonal()[:,None]).square().mean()
            if loss<best:
                best=loss
                self.penalty=float(reg)
                self.weights=weights

    def __call__(self,x):
        if self.penalty is None:return x.new_zeros(len(x),self.weights.size(1))
        d=(1-F.normalize(x.double())@self.x.T).clamp_min(0)
        return ((-d/self.scale).exp()@self.weights).to(x.dtype)


def adapt(probs,x,reference,*,chronological=False):
    bank,target=reference
    sim=F.normalize(x)@F.normalize(bank).T
    if chronological:
        if len(x)!=len(bank):raise ValueError('Expected one ordered sequence')
        sim=sim.masked_fill(torch.ones_like(sim,dtype=torch.bool).triu(),-torch.inf)
    confidence,j=sim.max(1)
    accept=(confidence>.96)&(probs.amax(1)<.90)
    return torch.where(accept,target[j],probs.argmax(1))


def score(base,choice,y):
    first=base.argmax(1)==y
    last=choice==y
    return dict(n=len(y),before=int(first.sum()),after=int(last.sum()),
                gained=int((~first&last).sum()),lost=int((first&~last).sum()))


def evaluate(rows,prior,model):
    if not rows or not prior:return {}
    x,y=unpack_cost(rows)
    p=model(x)
    support=unpack_cost(prior)
    fixed=adapt(p,x,support)
    features,labels=support
    residual=Residual(features,F.one_hot(labels,3)-model(features))
    corrected=(p+residual(x)).argmax(1)
    seen={r['key'] for r in prior}
    fresh=torch.tensor([r['key'] not in seen for r in rows])
    return dict(previous=score(p,fixed,y),novel=score(p[fresh],fixed[fresh],y[fresh]),
                residual=score(p,corrected,y),penalty=residual.penalty,
                residual_novel=score(p[fresh],corrected[fresh],y[fresh]),
                prefix=score(p,adapt(p,x,(x,y),chronological=True),y))


def experiment():
    cost=load_cost()
    if cost is None:raise ValueError('Run sts2_card_cost.py first')
    path=OUT/'winner-request.json'
    job=read(path if path.exists() else OUT/'winner-done.json')
    first=None
    result=[]
    for i,record in enumerate(job.get('results',[])):
        d=torch.load(OUT/f'winner-trial-{i}.pt',map_location='cpu',weights_only=True)
        if d.get('group',job['group'])!=job['group'] or d['result']!=record['result']:
            raise ValueError('Stale trial data')
        rows=examples({i:d})
        if not rows:continue
        if i==0:
            first=rows
            x,y=unpack_cost(rows)
            p=cost(x)
            report=dict(prefix=score(p,adapt(p,x,(x,y),chronological=True),y))
        else:report=evaluate(rows,first,cost)
        result.append(dict(kind=record['kind'],**report))
    # The first evaluation battle is fixed before looking at future seeds.
    # Preserve earlier members of a split to avoid adapting on the test seed.
    from sts2_main_effects import cached
    cross=[]
    if first:
        main=examples({k:v for k,v in cached().items() if v['group']>=job['group']})
        for seed in dict.fromkeys(r['seed'] for r in main):
            if seed==first[0]['seed']:continue
            rows=[r for r in main if r['seed']==seed]
            cross.append(dict(seed=seed,**evaluate(rows,first,cost)))
    print(result,cross)
    write(OUT/'cost-transfer.json',dict(group=job['group'],results=result,main=cross))


def rolling():
    """Recompute shadow diagnostics from the bounded main buffer only."""
    from sts2_main_effects import cached
    cost=load_cost()
    if cost is None:return
    rows=examples(cached())
    folds=[]
    for seed in dict.fromkeys(r['seed'] for r in rows):
        test=[r for r in rows if r['seed']==seed and r['spent'] is not None]
        if not test:continue
        start=min(r['group'] for r in test)
        past=[r for r in rows if r['group']<start and r['seed']!=seed and r['spent'] is not None]
        if past:
            folds.append(dict(seed=seed,first_node=start,train=len(past),
                              **evaluate(test,past,cost)))
    write(OUT/'rolling-cost.json',dict(folds=folds))


if __name__=='__main__':
    torch.set_num_threads(1)
    experiment()
    rolling()
