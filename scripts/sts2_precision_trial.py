"""Test reduced vision precision against identical visual histories, offline only."""
import time
import argparse
from PIL import Image
from contextlib import nullcontext
from unittest.mock import patch
import torch
from sts2_online_policy import Actor
from sts2_online_grpo import load
from sts2_online_env import OUT,write,latency_summary
from sts2_unified_cache import DATA,read,encoder
from sts2_unified import endpoints
from sts2_bbm import Advisor,Episodes
from sts2_recovery_net import load as recovery
from sts2_visual_margin import MemoryRank


@torch.inference_mode()
def compare(split='val',start=0,stop=None):
    torch.set_num_threads(2)
    actor=Actor(static=True)
    state=load(actor)
    actor.advisor=Advisor(Episodes(state.get('visual_pairs_v1')),shadow=True)
    if (OUT/'recovery.pt').is_file():actor.recovery=recovery(OUT/'recovery.pt')
    mem=actor.rank_memory=MemoryRank(state.get('accepted_visual'))
    encoders={'fp32':actor.qwen}
    for k,dtype in [('fp16',torch.float16),('bf16',torch.bfloat16)]:
        if split=='test' and k=='bf16':continue
        encoders[k]=encoder('cuda',static=True,dtype=dtype)
    print({k:bool(e.graph) for k,e in encoders.items()},flush=True)
    rows=sorted(read(split),key=lambda r:r['image'])[start:stop]
    log={k:dict(success=0,lost=0,gained=0,invalid=0,switched=0) for k in encoders}
    elapsed={k:[] for k in encoders}
    errors={k:[] for k in encoders}
    previous=None
    for n,r in enumerate(rows):
        path=DATA/r['image']
        if path.parent!=previous:actor.reset()
        previous=path.parent
        old=(actor.large.prev,list(actor.large.recent),set(mem.used),mem.calls,mem.changed,list(mem.switches))
        def restore(snapshot):
            actor.large.prev,actor.large.recent,used,mem.calls,mem.changed,switches=snapshot
            mem.used,mem.switches=used.copy(),switches.copy()
        ref=endpoints(torch.tensor([r['action']]))[0]
        def point(action):
            if action is None:return torch.full((4,),-10.)
            y=torch.tensor(action)
            return torch.cat([y[y[:,2]>=.5][0,:2],y[-1,:2]])
        def dist(a,b):
            return float(((a-b).view(2,2)*torch.tensor([1920,1080])).norm(dim=-1).max())
        # Reuse identical decoded RGB pixels. Only the encoder interval is timed.
        with Image.open(path) as im,patch('sts2_online_policy.open_frame',lambda p:nullcontext(im)):
            im.load()
            for k,embed in encoders.items():
                restore(old)
                def timed(images):
                    torch.cuda.synchronize()
                    begin=time.perf_counter()
                    output=embed(images)
                    torch.cuda.synchronize()
                    elapsed[k].append(1000*(time.perf_counter()-begin))
                    if not output.isfinite().all():raise ValueError('Nonfinite '+k+' encoder')
                    return output
                actor.qwen=timed
                out,sample=actor.act(path)
                pt=point(out)
                ok=dist(pt,ref)<=64
                if k=='fp32':
                    target=pt
                    baseline=ok
                    advanced=(actor.large.prev,list(actor.large.recent),set(mem.used),mem.calls,mem.changed,list(mem.switches))
                gap=dist(pt,target)
                if gap>64 and sample:
                    print('changed',n+start,k,'margin',float(-sample[3].topk(2).values.diff()[0,0]),
                          'ref',target.tolist(),'new',pt.tolist(),flush=True)
                if out is not None and target[0]>=0:errors[k].append(gap)
                log[k]['invalid']+=int(out is None)
                log[k]['switched']+=int(gap>64)
                log[k]['success']+=int(ok)
                log[k]['lost']+=int(baseline and not ok)
                log[k]['gained']+=int(not baseline and ok)
        restore(advanced)
        if n%128==127:print(n+1,log,flush=True)
    for k,v in log.items():
        v.update(encoder_ms=latency_summary(elapsed[k][2:]),max_distance=max(errors[k]),
                 graph=bool(encoders[k].graph),frames=len(rows))
    if not start and not stop:write(OUT/('precision-'+split+'.json'),log)
    print(log)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--split',choices=('val','test'),default='val')
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--stop',type=int)
    args=parser.parse_args()
    compare(args.split,args.start,args.stop)
