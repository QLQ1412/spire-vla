"""Upper bounds under frozen on-screen proposals. No policy training."""
import json,torch
from sts2_bbm_eval import ROOT,semantic,values
from sts2_bbm import gestures,directed

@torch.no_grad()
def diagnose(split):
    report=json.loads((ROOT/(split+'.json')).read_bytes())
    saved=torch.load(ROOT/(split+'.pt'),map_location='cpu',weights_only=True)
    assert report['head']==saved['head'] and report['manifest']==saved['manifest']
    ann=semantic(split).cpu()
    mask=(ann[:,0,0]>0)&((ann[:,:,4]*(ann[:,:,1]-ann[:,:,3]).abs()).sum(1)>.10)
    rows=saved['data']
    keys=[i for i in range(len(rows)) if mask[i] and rows[i] is not None]
    _,f,p,d=map(torch.cat,zip(*(rows[i] for i in keys)))
    score=p+d
    good=values((f[:,:,-4:]+1)/2,ann[keys])[:,:,2].bool()
    top=score.argmax(1,keepdim=True)
    drag=gestures(f)&(p>-100)
    miss=~good.gather(1,top)
    assert len(keys)-int(miss.sum())==report['results']['base']['correct']
    fixable=good&miss&drag&drag.gather(1,top)
    directed_mask=directed(f)
    different=directed_mask!=directed_mask.gather(1,top)
    gap=score.gather(1,top)-score
    best_other=score.masked_fill(~different|~drag,-1e5).argmax(1,keepdim=True)
    def count(mask):return int(mask.any(1).sum())
    # Even a perfect class vote can only promote the highest ranked
    # alternative of the other type, with at most 2*0.36 score change.
    ceiling=fixable&different&(gap<=.72)
    return dict(frames=int(mask.sum()),rejected=int(mask.sum())-len(keys),miss=count(miss),
        absent=count(miss&~good.any(1,keepdim=True)),eligible=count(fixable),
        close=count(fixable&(gap<=.72)),opposite=count(ceiling),
        perfect_binary_vote=count(ceiling.gather(1,best_other)),
        same_only=count(fixable.any(1,keepdim=True)&~(fixable&different).any(1,keepdim=True)))

if __name__=='__main__':
    torch.set_num_threads(2)
    report={s:diagnose(s) for s in ['val','test']}
    print(report)
    (ROOT/'limits.json').write_text(json.dumps(report,indent=2))
