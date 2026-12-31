"""Recurrent CUDA graph with an explicit reusable state buffer. Match full decoded trajectories."""
import torch,time
import numpy as np
from PIL import Image
from sts2_lab import LAB,setup,write,sha,read
from sts2_lab_runtime import load
from sts2_unified_cache import small,DATA
from sts2_spatial_flow import SCALE,SHIFT
from sts2_mouse_infer import decode,steady_click

class Graph:
    @torch.inference_mode()
    def __init__(self,model):
        self.model=model
        self.input=torch.zeros((1,216,384,3),device='cuda',dtype=torch.uint8)
        self.state=torch.zeros(1,160,device='cuda')
        m=model.base.net
        m.scale_flow=self.input.new_tensor(SCALE,dtype=torch.float)
        m.shift_flow=self.input.new_tensor(SHIFT,dtype=torch.float)
        other=torch.cuda.Stream()
        other.wait_stream(torch.cuda.current_stream())
        def f():
            model.prev=self.state
            out=model.sample(self.input)
            self.state.copy_(model.prev)
            return out
        with torch.cuda.stream(other):
            for _ in range(5):f()
        torch.cuda.current_stream().wait_stream(other)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.output=f()
        self.reset()

    @torch.inference_mode()
    def reset(self):
        self.state.zero_()

    @torch.inference_mode()
    def sample(self,x):
        self.input.copy_(x)
        self.graph.replay()
        return self.output

def summarize(arr):
    return dict(n=len(arr),p50=round(float(np.median(arr)),3),p90=round(float(np.quantile(arr,.9)),3))

@torch.inference_mode()
def run():
    setup()
    p=LAB/'temporal.student.pt'
    model=load(p)
    opt=Graph(load(p))
    timings={'io':[],'eager':[],'graph':[],'decode':[]}
    diff=[]
    pixels=[]
    bad=0
    rows=sorted(read('val'),key=lambda r:r['image'])
    for j,r in enumerate(rows):
        if not j%37:model.reset();opt.reset()
        t=time.perf_counter()
        with Image.open(DATA/r['image']) as im:x=torch.from_numpy(small(im))[None].cuda()
        torch.cuda.synchronize()
        timings['io'].append((time.perf_counter()-t)*1000)
        outputs=[]
        for name,net in [('eager',model),('graph',opt)][::1 if j%2 else -1]:
            t=time.perf_counter()
            raw=net.sample(x).cpu().numpy()[0]
            timings[name].append((time.perf_counter()-t)*1000)
            t=time.perf_counter()
            path=decode(steady_click(raw),(0,0,1920,1080))
            timings['decode'].append((time.perf_counter()-t)*1000)
            outputs.append((raw,path))
        (a,p1),(b,p2)=outputs
        bad+=int('rejected' in p1 or 'rejected' in p2 or p1['events']!=p2['events'])
        diff.append(np.abs(a-b).max())
        pixels.append(np.max(np.linalg.norm((a[:,:2]-b[:,:2])*[1920,1080],axis=1)))
    report=dict(sha=sha(p),ms={k:summarize(v[5:]) for k,v in timings.items()},
                changed_or_invalid=bad,max_error=float(max(diff)),max_px=float(max(pixels)),n=len(diff))
    write(LAB/'cuda.json',report)
    print(report,flush=True)
if __name__=='__main__':run()
