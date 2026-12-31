"""Read a committed real memory snapshot and audit it on fixed past screenshots."""
import json,torch
from sts2_bbm import Advisor,Episodes
from sts2_bbm_eval import ROOT,OUT,LAB,sha,read,semantic,values,DATA
from sts2_online_grpo import seed_for

@torch.no_grad()
def audit():
    state=torch.load(OUT/'state.pt',map_location='cpu',weights_only=True)['state']
    memory=Episodes(state.get('visual_pairs_v1'))
    report=dict(groups=state['groups'],updates=state['updates'],nodes=state['nodes'],pairs=len(memory),
        memory_bytes=sum(a.numel()*a.element_size() for a in memory.store or []))
    last=next((e for e in reversed(state['history']) if e['event']=='group'),None)
    report['latest_group']=last
    if memory.store:
        keys,pos,neg,strength=memory.store
        assert len(keys)<=memory.capacity and all(v.isfinite().all() for v in memory.store)
        assert (strength>0).all() and (strength<=1).all()
        assert torch.allclose(keys.norm(dim=-1),torch.ones(len(keys)),atol=1.e-4)
        report['different_keys']=len(torch.unique(keys,dim=0))
        report['same_state_recall']=0
        for k,a,b in zip(keys,pos,neg):
            delta=memory.query(k[None],torch.stack([a,b])[None],torch.zeros(1,2))
            report['same_state_recall']+=int(delta[0,0]>0)
    split='test'
    rows=read(split)
    exclude={seed_for(i) for i in range(state['run']+1)}
    seed={p:(p/'started').read_text(encoding='utf-8-sig').strip().upper()
          for p in {(DATA/r['image']).parent for r in rows}}
    saved=torch.load(ROOT/'test.pt',map_location='cpu',weights_only=True)
    assert saved['manifest']==sha(LAB.parent/'act1-test.jsonl')
    compare=Advisor(memory,shadow=False)
    report['audit_head']=saved['head']
    ann=semantic(split).cpu()
    label=values(torch.cat([(saved['data'][i][1][:,:,-4:]+1)/2 for i in range(len(rows))]),ann)
    fixed=harmed=0
    for i,(h,f,p,d) in saved['data'].items():
        path=DATA/rows[i]['image']
        if seed[path.parent] in exclude:continue
        out=compare(path,h,f,p,d)
        a,b=int((p+d).argmax()),int((out+d).argmax())
        fixed+=int(label[i,b,2]>label[i,a,2])
        harmed+=int(label[i,b,2]<label[i,a,2])
    report['other_seeds']=dict(seeds=len(set(seed.values())-exclude),fixed=fixed,harmed=harmed,**compare.counts)
    print(report)
    (ROOT/'live-memory.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':
    torch.set_num_threads(2)
    audit()
