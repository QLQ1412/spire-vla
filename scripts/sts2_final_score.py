"""Score locked policy and two historical baselines with the same inference pipeline."""
import json,torch,numpy as np
from collections import Counter
from sts2_final_refine import challenge
from sts2_final_fit import OUT,ROOT,checked,atomic,sha,selected,measure,data,read
from sts2_mouse_infer import steady_click,decode
from sts2_unified_compare import hand_matches

def score(final=False):
    torch.set_num_threads(3)
    checked()
    tag='final' if final else 'winner'
    meta=json.loads((OUT/(tag+'.json')).read_bytes())
    if meta['sha256']!=sha(OUT/(tag+'.pt')) or meta['audit']!=sha(OUT/'audit.json'):raise ValueError('Changed')
    case=challenge()
    ds=data('test')
    rows=read('test')
    audit=list(map(json.loads,(ROOT/'audit-test.jsonl').read_bytes().splitlines()))
    policy=selected('supervised')
    report=json.loads((OUT/'heldout.json').read_bytes()) if final else {}
    models=[('final',OUT/'final.pt')] if final else [('supervised',None),('reward',ROOT/'pure-fit/reward.pt'),('winner',OUT/'winner.pt')]
    for model,file in models:
        if file:policy.load_state_dict(torch.load(file,weights_only=True,map_location='cpu'))
        stats,pred=measure(policy,ds)
        cards=hand_matches(rows,{r['image']:y for r,y in zip(rows,pred,strict=True)})
        xy=lambda a:np.stack((a[np.arange(len(a)),(a[:,:,2]>=.5).argmax(1),:2],a[:,-1,:2]),1)
        valid=np.array(['rejected' not in decode(a,(0,0,1920,1080)) for a in pred])
        hit=(np.linalg.norm((xy(pred)-xy(ds[2].cpu().numpy()))*[1920,1080],axis=2).max(1)<=64)&valid
        groups={}
        for key in sorted({r['seed'] for r in audit}):
            ids=[i for i,r in enumerate(audit) if r['seed']==key]
            groups[key]=dict(n=len(ids),hit=int(hit[ids].sum()))
        boss=[i for i,r in enumerate(audit) if r['floor']==17 and r['kind']=='drag']
        inventory=[]
        for a in policy.sample(*case).cpu().numpy():
            e=decode(steady_click(a),(0,0,1920,1080))['events']
            inventory.append([(t['x'],t['y']) for t in e if t['kind']=='down'])
        report[model]=dict(heldout=stats,per_seed=groups,card=cards,boss=dict(n=len(boss),hit=int(hit[boss].sum())),inventory=inventory)
        print(model,stats,cards,report[model]['boss'],inventory,flush=True)
        atomic(OUT/'heldout.json',json.dumps(report,indent=2))
if __name__=='__main__':
    import sys
    score('--final' in sys.argv)
