"""Retrospective comparison on turns with matching hidden labels, for scoring only."""
import torch,json
from collections import defaultdict
from itertools import combinations
from sts2_threat import Threat,ROOT
from sts2_turn_data import split

def pairs():
    rows=defaultdict(dict)
    for t in map(json.loads,(ROOT/'turns.jsonl').read_bytes().splitlines()):
        if not t['closed']:continue
        final=t['steps'][-1]['after']
        for i,step in enumerate(t['steps']):
            if step['action']=='end' or not step['progress']:continue
            a=step['before']
            if a['turn']!=step['after']['turn']:continue
            key=(t['seed'],t['floor'],a['turn'],a['hp'],a['energy'],a['block'],tuple(sorted(a['enemy'].items())),
                tuple(x[0] for x in a['hand']))
            damage=sum(a['enemy'].values())-sum(final['enemy'].values())
            rec=dict(loss=t['loss'],damage=damage,step=step,final=i==len(t['steps'])-2)
            rows[key].setdefault(step['action'],[]).append(rec)
    for key,bucket in rows.items():
        if len(bucket)<2:continue
        for g,h in combinations(bucket.values(),2):
            mean=lambda g:sum(t['loss'] for t in g)/len(g)
            if abs(mean(g)-mean(h))<1:continue
            if mean(g)>mean(h):g,h=h,g
            yield split(key[0]),g[0],h[0]

@torch.no_grad()
def run():
    torch.set_num_threads(2)
    net=Threat().eval().cuda()
    net.load_state_dict(torch.load(ROOT/'threat.pt',weights_only=True,map_location='cpu'))
    result={}
    for name in ['train','val','test']:
        z=torch.load(ROOT/(name+'.pt'),weights_only=True)
        lookup={k:i for i,k in enumerate(z['paths'])}
        obs=[]
        for tag,a,b in pairs():
            if tag!=name:continue
            if any(x['step']['image'] not in lookup for x in (a,b)):continue
            ids=[lookup[x['step']['image']] for x in (a,b)]
            xy=z['xy'][ids].cuda()
            x=z['image'][ids].cuda()
            risk,hp=net.estimate(net(x,xy[None].expand(2,-1,-1)))
            delta=hp[:,1]-hp[:,0]
            obs.append(dict(delta=delta.tolist(),hit=bool(delta.mean()>0),stable=bool(delta.min()>0),
                last=a['final'] and b['final']))
        result[name]=dict(n=len(obs),correct=sum(o['hit'] for o in obs),
            both_views=sum(o['stable'] for o in obs),last=sum(o['last'] for o in obs))
        print(name,result[name])
    (ROOT/'pairs.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':run()
