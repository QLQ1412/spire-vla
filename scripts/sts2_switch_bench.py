"""Compare the same PNGs in the same order, including decode, before and after graph capture."""
import torch,time,json,numpy as np,gc
from sts2_lab_switch import LAB,setup,sha,read,DATA,endpoints,summary,decode,predictor,write,steady_click
from sts2_combat_grpo import vision
from sts2_lab import teacher

@torch.inference_mode()
def run():
    setup()
    rows=sorted(read('val'),key=lambda r:r['image'])
    ck=LAB/'switch.policy.json'
    out=dict(sha=sha(ck))
    ref=[]
    for mode in ('optimized','eager','qwen'):
        if mode=='qwen':
            base=teacher()
            embed=vision()
            def model(p):return steady_click(base.sample(*embed(p))[0].cpu().numpy())
            model.reset=lambda:None
            model.fast=0
        else:model=predictor(ck,optimized=mode=='optimized')
        model(DATA/rows[0]['image'])
        model.reset()
        model.fast=0
        last=None
        elapsed=[]
        ok=bad=changed=0
        for i,r in enumerate(rows):
            p=DATA/r['image']
            if last!=p.parent:model.reset()
            last=p.parent
            start=time.perf_counter()
            a=model(p)
            result=decode(a,(0,0,1920,1080))
            elapsed.append(1000*(time.perf_counter()-start))
            if mode=='optimized':ref.append(result['events'])
            if mode=='eager':changed+=int(ref[i]!=result['events'])
            hit,valid=summary(a[None],endpoints(torch.tensor([r['action']])).numpy())
            ok+=int(hit[0]);bad+=int(not valid[0])
        out[mode]=dict(n=len(rows),p50=float(np.median(elapsed)),mean=float(np.mean(elapsed)),
                       p90=float(np.quantile(elapsed,.90)),fast=model.fast,hit=ok,rejected=bad)
        if mode=='eager':out['changed_events']=changed
        print(mode,out[mode],changed,flush=True)
        write(LAB/'switch-bench.json',out)
        del model
        gc.collect()
        torch.cuda.empty_cache()
if __name__=='__main__':run()
