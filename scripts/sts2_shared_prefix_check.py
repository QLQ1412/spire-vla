"""Compare both visual paths after CUDA graph replay on cached validation screenshots."""
from sts2_online_policy import *
from sts2_lab import stream,write
import time

@torch.inference_mode()
def check():
    torch.set_num_threads(2)
    graph=Proposals(student(LAB/'rank.student.pt'))
    net=load(LAB/'retry.hybrid.pt').base
    assert graph.compatible(net)
    timings=[[],[]]
    n=changed=0
    for xs,qs,_ in stream('val'):
        for x,q in zip(xs.cuda().split(1),qs.cuda().split(1)):
            graph(x)
            outs=[]
            for k in [n%2,1-n%2]:
                torch.cuda.synchronize()
                start=time.perf_counter()
                fields=graph.extend(net,q) if k else split(net,x,q)
                torch.cuda.synchronize()
                timings[k].append((time.perf_counter()-start)*1000)
                outs.append(propose(net,x,q,fields))
            changed+=int(any(not torch.equal(a,b) for a,b in zip(*outs)))
            n+=1
    result=dict(n=n,changed=changed,median_ms=[torch.tensor(t[5:]).median().item() for t in timings])
    print(result)
    write(LAB/'shared-prefix.json',result)
    assert changed==0

if __name__=='__main__':check()
