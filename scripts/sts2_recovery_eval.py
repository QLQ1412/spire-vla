"""End-to-end regression for the optional spatial proposal. No simulator calls."""
from sts2_online_policy import Actor,torch
from sts2_rest_data import DATA,ROOT
from sts2_recovery_fit import TRAIN_SEEDS
from sts2_recovery_net import load
from sts2_online_env import OUT
from collections import Counter
import json,math

def served(path,net):
    net.reset()
    raw,_=net.act(path)
    if not raw:return None
    down=next(a for a in raw if a[2]>.5)
    return [down[:2],raw[-1][:2]]

def run():
    torch.set_num_threads(2)
    net=Actor()
    net.head.load_state_dict(torch.load(OUT/'group9.pt',map_location='cpu',weights_only=True)['head'])
    extra=load(ROOT/'recovery.pt')
    sample=torch.load(ROOT/'pilot.pt',map_location='cpu',weights_only=True)
    records=[]
    for i,rel in enumerate(sample['paths']):
        path=DATA/rel
        if path.parent.name in TRAIN_SEEDS:continue
        hp,active,_=sample['meta'][i].tolist()
        if not active:continue
        net.recovery=None
        before=served(path,net)
        net.recovery=extra
        after=served(path,net)
        buttons=[list(map(int,s.split()[-2:])) for s in path.with_suffix('.state').read_text().splitlines() if s.startswith('NRestSiteButton')]
        def hits(a):
            return bool(a and max(math.dist((x*1920,y*1080),buttons[0]) for x,y in a)<=55)
        records.append(dict(path=rel,hp=hp,before=hits(before),after=hits(after),changed=before!=after,valid=bool(after)))
    counts=Counter()
    for r in records:
        bucket='low' if r['hp']<=44 else 'high' if r['hp']>=60 else 'medium'
        counts[bucket]+=1
        for key in ('before','after','changed','valid'):counts[bucket+'_'+key]+=int(r[key])
    print(counts,net.recovery_stats,flush=True)
    (ROOT/'endpoints.json').write_text(json.dumps(dict(counts=counts,stats=net.recovery_stats,rows=records),indent=2))
if __name__=='__main__':run()
