"""Paired, interleaved replays of the current actor. No game or training writes."""
import argparse
import mmap
import struct
import time
import uuid
from collections import defaultdict
from pathlib import Path
from PIL import Image
import torch
from sts2_frame import LENGTH,MAGIC,SIZE
from sts2_online_env import OUT,write,latency_summary as summary
from sts2_online_grpo import load
from sts2_online_policy import Actor
from sts2_recovery_net import load as recovery
from sts2_bbm import Advisor,Episodes
from sts2_visual_margin import MemoryRank
from sts2_unified_cache import DATA,read


def bench(limit,shared=False):
    torch.set_num_threads(2)
    torch.manual_seed(591)
    actor=Actor(static=True)
    state=load(actor)
    actor.rank_memory=MemoryRank(state.get('accepted_visual'))
    actor.advisor=Advisor(Episodes(state.get('visual_pairs_v1')),shadow=True)
    if (OUT/'recovery.pt').is_file():actor.recovery=recovery(OUT/'recovery.pt')
    rows=sorted(read('val'),key=lambda r:r['image'])[:limit]
    print('vision graph',bool(actor.qwen.graph),'flows',len(actor.flows),'frames',len(rows),flush=True)
    for r in rows[:8]:actor.act(DATA/r['image'])
    results=dict(group=state['groups'],vision_graph=bool(actor.qwen.graph),frames=len(rows),shared=shared,
                 changed_paths=0,changed_samples=0,invalid=0)
    times={k:[] for k in ('reference','accelerated')}
    stages=defaultdict(list)
    # Replay both variants from the same visual history before advancing.
    last=None
    token=uuid.uuid4().hex
    for i,r in enumerate(rows):
        path=DATA/r['image']
        if last!=path.parent:actor.reset()
        last=path.parent
        if shared:
            with Image.open(path) as im:
                if im.size!=SIZE:raise ValueError('Shared replay requires 1080p input')
                buf=mmap.mmap(-1,LENGTH,tagname=f'SpireVLA-{token}-{i}')
                buf.write(struct.pack('<II',MAGIC,i))
                buf.write(im.convert('RGB').tobytes())
        mem=actor.rank_memory
        prev=(actor.large.prev,list(actor.large.recent),set(mem.used),mem.calls,mem.changed,list(mem.switches))
        pair=[]
        for fast in (i%2==0,i%2!=0):
            actor.large.prev,actor.large.recent,used,mem.calls,mem.changed,switches=prev
            mem.used,mem.switches=used.copy(),switches.copy()
            actor.static=fast
            if actor.qwen.graph:actor.qwen.graph.enabled=fast
            n=actor.fast
            torch.cuda.synchronize()
            t=time.perf_counter()
            action,row=actor.act(Path(token)/f'{i:07}.rgb' if shared and fast else path)
            torch.cuda.synchronize()
            times['accelerated' if fast else 'reference'].append((1000*(time.perf_counter()-t),actor.fast!=n))
            pair.append((action,row))
        (a,x),(b,y)=pair
        if i<32:
            # Profile separately. Device synchronization perturbs wall time.
            actor.large.prev,actor.large.recent,used,mem.calls,mem.changed,switches=prev
            mem.used,mem.switches=used.copy(),switches.copy()
            actor.static=True
            if actor.qwen.graph:actor.qwen.graph.enabled=True
            checkpoints=[time.perf_counter()]
            pieces={}
            def mark(label):
                torch.cuda.synchronize()
                checkpoints.append(time.perf_counter())
                pieces[label]=1000*(checkpoints[-1]-checkpoints[-2])
            actor.act(Path(token)/f'{i:07}.rgb' if shared else path,mark=mark)
            mark('decode')
            for k,v in pieces.items():stages[('qwen/' if 'encoder' in pieces else 'student/')+k].append(v)
        if shared:buf.close()
        results['changed_paths']+=int(a!=b)
        results['invalid']+=int(a is None or b is None)
        results['changed_samples']+=int((x is None)!=(y is None) or
            (x is not None and not all(torch.equal(u,v) for u,v in zip(x,y,strict=True))))
        if i%100==99:print(i+1,results,flush=True)
    for k,rows in times.items():
        results[k]={name:summary([v for v,small in rows if gate is None or gate==small])
                    for name,gate in [('all',None),('student',True),('qwen',False)]}
    results['peak_mib']=round(torch.cuda.max_memory_allocated()/2**20)
    results['profile_median']={k:summary(v)['p50'] for k,v in stages.items()}
    print(results,flush=True)
    write(OUT/('actor-shared.json' if shared else 'actor-bench.json'),results)
    if results['changed_paths'] or results['changed_samples']:raise RuntimeError('Frozen replay mismatch')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--limit',type=int,default=514)
    parser.add_argument('--shared',action='store_true')
    args=parser.parse_args()
    bench(args.limit,args.shared)
