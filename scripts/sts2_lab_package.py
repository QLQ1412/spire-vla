"""Package ranked policies and check actual sequential execution without an encoder cache."""
import torch,json,time
import numpy as np
from sts2_lab import LAB,sha,setup,write,read,endpoints
from sts2_lab_runtime import load
from sts2_lab_temporal import predecessor
from sts2_unified_cache import DATA
from sts2_mouse_infer import steady_click,decode
from PIL import Image

@torch.inference_mode()
def check(policy,name):
    rows=read(name)
    order=sorted(range(len(rows)),key=lambda i:rows[i]['image'])
    prev=predecessor(rows).cpu().tolist()
    last=None
    rejected=good=reset=0
    time_ms=[]
    from sts2_unified_cache import small
    for i in order:
        row=rows[i]
        if last!=prev[i] and hasattr(policy,'reset'):
            reset+=1
            policy.reset()
        last=i
        t=time.perf_counter()
        with Image.open(DATA/row['image']) as im:x=torch.from_numpy(small(im))[None].cuda()
        pred=steady_click(policy.sample(x,None)[0].cpu().numpy())
        d=decode(pred,(0,0,1920,1080))
        time_ms.append((time.perf_counter()-t)*1000)
        if 'rejected' in d:rejected+=1;continue
        def ends(a):
            return np.stack([a[(a[:,2]>=.5).argmax(),:2],a[-1,:2]])
        good+=int((np.linalg.norm((ends(pred)-ends(np.asarray(row['action'])))*[1920,1080],axis=1)<=64).all())
    return dict(n=len(rows),hit=good,rejected=rejected,reset=reset,
                p50_ms=round(float(np.median(time_ms[1:])),2),p90_ms=round(float(np.quantile(time_ms[1:],.9)),2))

def export():
    setup()
    source=LAB/'rank.student.pt'
    meta=json.loads((LAB/'bundles.json').read_bytes())['rank']
    assert sha(source)==meta['sha']
    pack=torch.load(source,map_location='cpu',weights_only=True)
    report={}
    for key in ['risk','temporal']:
        if key=='risk':pack['risk']=torch.load(LAB/'risk.pt',map_location='cpu',weights_only=True)
        else:pack['change']=torch.load(LAB/'temporal.pt',map_location='cpu',weights_only=True)
        pack['key']='kd-42-rank-'+key
        file=LAB/(key+'.student.pt')
        tmp=file.with_suffix('.tmp')
        torch.save(pack,tmp)
        net=load(tmp)
        info=dict(parameters=sum(a.numel() for a in net.parameters()),sha=sha(tmp),bytes=tmp.stat().st_size)
        for split in ['val','test']:
            info[split]=check(net,split)
            print(key,split,info[split],flush=True)
            if info[split]['rejected']:raise ValueError('Invalid standalone mouse sequence')
        tmp.replace(file)
        report[key]=info
        write(LAB/'sequential.json',report)
if __name__=='__main__':export()
