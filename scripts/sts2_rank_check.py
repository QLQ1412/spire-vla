"""Compare adjacent committed heads on the identical observed candidate set."""
import json
import torch
from sts2_online_policy import Delta,distribution,LAB,sha
from sts2_online_env import OUT
from sts2_bbm import Episodes

@torch.no_grad()
def compare(before,after,rows,episodes=None):
    h,f,p=rows[:3]
    old=distribution(before,h,f,p)
    new=distribution(after,h,f,p)
    a,b=old.argmax(1),new.argmax(1)
    flips=torch.where(a!=b)[0].tolist()
    result=dict(frames=len(h),changes=len(flips),kl=float((old.exp()*(old-new)).sum(1).mean()),
                max_logit_shift=float(((old-new)*1.3).abs().max()))
    if episodes is None:return result
    result['diffs']=[]
    for i in range(len(h)):
        d=episodes.query(h[i:i+1],f[i:i+1],p[i:i+1])[0]
        if i not in flips and not d.any():continue
        key=lambda j:((f[i,j,-4:]+1)/2).tolist()
        result['diffs'].append(dict(frame_in_node=i+1,old=key(a[i]),new=key(b[i]),old_idx=int(a[i]),
            new_idx=int(b[i]),shift=d.tolist(),previous=(old[i]*1.3).tolist(),current=(new[i]*1.3).tolist()))
    result['max_logp_error']=float((new-rows[3]).abs().max())
    result['index_mismatch']=int((b!=rows[4]).sum())
    return result

def run():
    torch.set_num_threads(2)
    def load(file):
        obj=torch.load(OUT/file,map_location='cpu',weights_only=True)
        assert obj['config']==sha(LAB/'switch.policy.json')
        m=Delta()
        m.load_state_dict(obj['head'])
        return m,obj['state']
    old,s=load('before-rank-13.pt')
    new,t=load('after-rank-13.pt')
    _,live=load('verified-rank-13.pt' if (OUT/'verified-rank-13.pt').exists() else 'state.pt')
    assert live['last_verify']['group']==t['groups']==s['groups']+1
    assert live['last_verify']['seed']==s['before']['rng']['seed']
    result=dict(verify=live['last_verify'],on_policy_frames=compare(old,new,
                live['last_verify_rows'][0],Episodes(t['visual_pairs_v1'])))
    for name in ['val','test']:
        cache=torch.load(LAB/'bbm'/(name+'.pt'),map_location='cpu',weights_only=True)
        assert cache['manifest']==sha(LAB.parent/f'act1-{name}.jsonl')
        rows=list(map(torch.cat,zip(*(r for r in cache['data'].values() if r))))
        result[name]=compare(old,new,rows)
    (OUT/'group5-comparison.json').write_text(json.dumps(result,indent=2))
    print(result)
if __name__=='__main__':run()
