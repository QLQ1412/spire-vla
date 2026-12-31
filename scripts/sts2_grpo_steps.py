"""Measure whether taking more optimizer steps changes the actual chosen action."""
import torch
from sts2_grpo_ablation import groups,run_fold
from sts2_online_env import OUT,write
from sts2_online_policy import Delta,update,LAB,sha
from sts2_online_rank import comparison,unpack

def main():
    torch.set_num_threads(1)
    dataset=groups()
    cache=torch.load(LAB/'bbm/val.pt',map_location='cpu',weights_only=True)
    assert cache['manifest']==sha(LAB.parent/'act1-val.jsonl')
    h,f,p,_=map(torch.cat,zip(*(row for row in cache['data'].values() if row is not None)))
    report={}
    for steps in (2,8,16,32,64):
        rows=[]
        for group,data in sorted(dataset.items()):
            head=Delta()
            head.load_state_dict(data['head'])
            with torch.no_grad():before=(p+head(h,f)).argmax(1)
            info=update(head,unpack(data['branches']),data['scores'],data['bank'],steps=steps)
            with torch.no_grad():after=(p+head(h,f)).argmax(1)
            folds=[run_fold(data,i,False,1.,steps=steps) for i in range(4)]
            mean=sum(data['scores'])/4
            rows.append(dict(group=group,held=sum((x['score']-mean)*x['change']>0 for x in folds),
                skip=info.get('skipped'),kl=info.get('kl',0),scale=info.get('step_scale',0),
                changes=int((after!=before).sum()),greedy=comparison(head,unpack(data['greedy'])[0])))
        metrics=dict(heldout=sum(r['held'] for r in rows),folds=len(rows)*4,
            greedy=sum(r['greedy']['changes'] for r in rows),drags=sum(r['greedy']['drags'] for r in rows),
            unrelated=sum(r['changes'] for r in rows),validation=len(h)*len(rows),
            rejected=sum(bool(r['skip']) for r in rows))
        report[steps]=dict(summary=metrics,rows=rows)
        print(steps,metrics,flush=True)
    write(OUT/'step-sweep.json',report)
if __name__=='__main__':main()
