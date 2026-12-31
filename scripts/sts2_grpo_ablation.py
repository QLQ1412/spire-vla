"""Branch-held-out diagnostic. Never changes the live policy or game state."""
import itertools
import torch
from torch import nn
from sts2_online_env import OUT, write
from sts2_online_policy import Delta, distribution, update
from sts2_online_rank import unpack, comparison

class RelativeDelta(nn.Module):
    """Train a low rank interaction of scene and candidate on top of a frozen head."""
    def __init__(self,head):
        super().__init__()
        self.base=head.requires_grad_(False)
        self.visual=nn.Linear(160,32)
        self.local=nn.Linear(100,32)
        self.out=nn.Linear(32,1,bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self,h,f):
        v=torch.nn.functional.layer_norm(h,(160,))
        delta=self.local(f)*self.visual(v)[:,None]
        return self.base(h,f)+torch.tanh(self.out(delta).squeeze(-1))

def run_fold(data,test,relative,frac,seed=591,steps=None):
    torch.manual_seed(seed)
    head=Delta()
    head.load_state_dict(data['head'])
    if relative:head=RelativeDelta(head)
    train=[i for i in range(4) if i!=test]
    scores=data['scores']
    train_scores=[scores[i] for i in train]
    rows=unpack(data['branches'])
    info=update(head,[rows[i] for i in train],train_scores,data['bank'],entropy_fraction=frac,steps=steps)
    with torch.no_grad():
        h,f,p,old,a=data['branches'][test]
        lp=distribution(head,h,f,p)
        change=(lp-old).gather(1,a[:,None]).mean().item()
        kl=(old.exp()*(old-lp)).sum(-1).mean().item()
        return dict(score=scores[test],change=change,kl=kl,skip=info.get('skipped'),
                    switches=comparison(head,unpack(data['greedy'])[0])['changes'])

def groups():
    data={}
    paths=[OUT/(file+'.pt') for file in ('group8','group9','before-prototype','boss-04446C2577D','state')]
    for path in paths+sorted((OUT/'group-cache').glob('*.pt')):
        if not path.exists():continue
        combat=torch.load(path,map_location='cpu',weights_only=True)['state'].get('last_combat')
        if not combat or len(combat['branches'])!=4:continue
        if path.parent.name=='group-cache' and combat['group']<23:continue
        data[combat['group']]=combat
    return data

def experiments():
    torch.set_num_threads(1)
    data=groups()
    from sts2_grpo_consensus import prospective
    prospective(data)
    from sts2_transfer import report as transfer_report
    transfer_report(data)
    from sts2_cost_transfer import rolling
    rolling()
    from sts2_visual_effects import benchmark
    effects=benchmark(data)
    if 'skipped' not in effects:
        write(OUT/'visual-effects.json',effects)
    summary={}
    for relative,frac in itertools.product((False,True),(1.,.5,.25)):
        rows=[]
        for seed in ([591,101,409,601,877] if relative else [591]):
            for group,d in data.items():
                for i in range(4):
                    rows.append(dict(group=group,held=i,seed=seed,**run_fold(d,i,relative,frac,seed)))
        # Compare each held-out branch to its training-set mean, over all actions.
        def signed(row):
            scores=data[row['group']]['scores']
            return row['change']*(1 if row['score']>sum(scores)/4 else -1)
        usable=[r for r in rows if not r['skip'] and r['score']!=sum(data[r['group']]['scores'])/4]
        info=dict(folds=len(rows),usable=len(usable),correct=sum(signed(r)>0 for r in usable),
                  switches=sum(r['switches'] for r in rows),max_kl=max(r['kl'] for r in rows),
                  signed_mean=sum(map(signed,usable))/max(1,len(usable)),
                  per_seed={k:sum(signed(r)>0 for r in usable if r['seed']==k) for k in sorted(set(r['seed'] for r in rows))})
        name=('relative' if relative else 'baseline')+f'-{frac:g}'
        print(name,info)
        summary[name]=dict(summary=info,rows=rows)
    write(OUT/'held-out-grpo.json',summary)

if __name__=='__main__':experiments()
