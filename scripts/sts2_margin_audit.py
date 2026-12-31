"""Offline screen-specific switch test, without injecting any actions into the game."""
import torch
from sts2_online_env import OUT,write
from sts2_online_policy import Delta,LAB,sha
from sts2_online_rank import unpack
from sts2_visual_margin import MemoryRank,propose_local

@torch.no_grad()
def evaluate(head,store,rows):
    rank=MemoryRank(store)
    for h,f,p,*_ in rows:
        rank(h,f,p,head(h,f))
    return rank.switches

@torch.no_grad()
def audit(state,d,weights):
    head=Delta()
    head.load_state_dict(weights)
    trace=unpack(d['greedy'])[0]
    branches=unpack(d['branches'])
    candidate=propose_local(head,trace,d['result'],branches,d['trials'])
    report=dict(seed=state['before']['rng']['seed'] if state.get('before') else None,
                floor=d['result']['floor'],branches=len(branches))
    if not candidate:return dict(report,skipped='No consistent alternative')
    patch,proposal=candidate
    report.update(proposal=proposal,main=evaluate(head,patch,trace),
                  exploration=[evaluate(head,patch,row) for row in branches])
    val=torch.load(LAB/'bbm/val.pt',map_location='cpu',weights_only=True)
    if val['manifest']!=sha(LAB.parent/'act1-val.jsonl'):raise ValueError('Manifest mismatch')
    frames=[row for row in val['data'].values() if row is not None]
    report['validation']=dict(total=len(frames),switches=sum(len(evaluate(head,patch,[row])) for row in frames))
    # Earlier combats are independent negatives. Exclude this seed and this room.
    negative=changed=0
    for file in ('group8','group9','before-prototype','boss-04446C2577D'):
        src=torch.load(OUT/(file+'.pt'),map_location='cpu',weights_only=True)['state']['last_combat']
        if src.get('before',{}).get('rng',{}).get('seed')==report['seed']:continue
        if src['trials'][0]['floor']==report['floor']:continue
        for row in unpack(src['greedy']+src['branches']):
            negative+=len(row)
            changed+=len(evaluate(head,patch,row))
    report['other_combats']=dict(total=negative,switches=changed)
    return report

if __name__=='__main__':
    torch.set_num_threads(1)
    data=torch.load(OUT/'group23-partial.pt',map_location='cpu',weights_only=True)
    state=data['state']
    result=audit(state,state['pending'],data['head'])
    write(OUT/'boss-margin.json',result)
    print(result)
