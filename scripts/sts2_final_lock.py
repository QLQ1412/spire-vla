"""Pin the corrected policy independently of the upcoming experiments."""
import hashlib,json,os,shutil,torch
from sts2_final_fit import OUT,checked,sha,atomic

def save_inventory_guard(fit):
    rows=json.loads((fit/'alignment.json').read_bytes())
    target=next(r for r in rows if r['kind']=='full_potion')
    batch=target['image'].split('/')[1]
    group=[r for r in rows if r['image'].split('/')[1]==batch]
    idx=group.index(target)
    cache=torch.load(OUT/'feature-window'/(batch+'.pt'),map_location='cpu',weights_only=True)
    if cache['signature']!=hashlib.sha256(json.dumps(group,sort_keys=True).encode()).hexdigest():
        raise ValueError('Inventory regression sample cache mismatch')
    dest=OUT/'inventory-case.pt'
    torch.save(tuple(v[idx:idx+1].clone() for v in cache['values']),dest.with_suffix('.tmp'))
    os.replace(dest.with_suffix('.tmp'),dest)

def lock():
    checked()
    selection=json.loads((OUT/'winner.json').read_bytes())
    fit=OUT/'constrained'
    update=json.loads((fit/'result.json').read_bytes())
    assert update['start_sha256']==selection['sha256']==sha(OUT/'winner.pt')
    assert update['candidate_sha256']==sha(fit/'candidate.pt')
    selected=next(i for i in update['history'] if i['step']==update['selected'])
    assert selected['inventory']['hit']==selected['inventory']['n'] and not selected['val']['rejected']
    assert selected['val']['hit']>=selection['selected']['val']['hit']-3
    dest=OUT/'final.pt'
    if dest.exists() and sha(dest)!=update['candidate_sha256']:raise ValueError('Existing final differs')
    save_inventory_guard(fit)
    shutil.copyfile(fit/'candidate.pt',dest.with_suffix('.tmp'))
    os.replace(dest.with_suffix('.tmp'),dest)
    report=dict(sha256=sha(dest),selected=selected,audit=sha(OUT/'audit.json'),base=selection['selected'],
                base_sha256=selection['sha256'],replay_sha256=sha(fit/'alignment.json'))
    atomic(OUT/'final.json',json.dumps(report,indent=2))
    print(dest,report['sha256'])
if __name__=='__main__':lock()
