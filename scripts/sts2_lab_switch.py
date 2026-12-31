"""A conditional visual policy. Only encode difficult screens in the Qwen backbone."""
import torch,json,time,numpy as np
from PIL import Image
from sts2_lab import LAB,setup,write,sha,read,endpoints,stream
from sts2_hybrid import load,shrink,predecessor
from sts2_lab_runtime import load as student
from sts2_lab_rank import propose
from sts2_lab import integrate
from sts2_lab_recurrence import same
from sts2_unified_cache import DATA,small,encoder,projection,project,read_rgb
from sts2_mouse_infer import decode,steady_click

def fast(model,x):
    inputs=propose(model.net,x,None)
    merit=inputs[2]+model.amount*model.judge(*inputs)
    score,idx=merit.topk(2,1)
    xy=inputs[1][torch.arange(len(x),device=x.device),idx[:,0]]
    path=integrate(model.net,inputs[0],xy,16)
    return xy,score[:,0]-score[:,1],path

def gate(xy,margin,threshold):
    return (xy[:,1]-xy[:,3]>.2)&(xy[:,3]>.12)&(margin>=threshold)

def summary(paths,y):
    pos=paths[np.arange(len(paths)),(paths[:,:,2]>=.5).argmax(1),:2]
    pts=np.stack([pos,paths[:,-1,:2]],1)
    ok=np.linalg.norm((pts-y.reshape(-1,2,2))*[1920,1080],axis=-1).max(1)<=64
    valid=np.array(['rejected' not in decode(a,(0,0,1920,1080)) for a in paths])
    return ok&valid,valid

@torch.inference_mode()
def test(name,net,fastnet,grid):
    rows=read(name)
    prev=predecessor(rows)
    batches=list(stream(name))
    memories=torch.cat([shrink(x.cuda()) for x,q,y in batches])
    last=memories[prev]
    last[prev<0]=0
    j=0
    results=[]
    for x,q,y in batches:
        for a,b,c in zip(x.split(20),q.split(20),y.split(20)):
            a=a.cuda()
            xy,margin,proposals=fast(fastnet,a)
            base=net.step(a,b.cuda(),last[j:j+len(a)])[0]
            results.append([xy,margin,proposals,base,endpoints(c.cuda())])
            j+=len(a)
    xy,margin,u,v,y=map(torch.cat,zip(*results))
    y=y.cpu().numpy()
    drags=(y[:,1]-y[:,3])>.2
    (fa,fv),(ba,bv)=[summary(np.stack([steady_click(p) for p in t.cpu().numpy()]),y) for t in (u,v)]
    results={}
    for key in grid:
        m=gate(xy,margin,float(key)).cpu().numpy()
        hit=np.where(m,fa,ba)
        results[str(key)]=dict(routed=int(m.sum()),n=len(m),foreign=int((m&~drags).sum()),baseline=int(ba.sum()),
            hit=int(hit.sum()),saved=int((m&fa&~ba).sum()),lost=int((m&~fa&ba).sum()),
            rejected=int((~np.where(m,fv,bv)).sum()))
    return results

class FastGraph:
    """The replay output is owned by the graph. Clone saved history across frames."""
    @torch.inference_mode()
    def __init__(self,model):
        from sts2_spatial_flow import SCALE,SHIFT
        self.model=model
        self.x=torch.zeros((1,216,384,3),dtype=torch.uint8,device='cuda')
        model.net.scale_flow=self.x.new_tensor(SCALE,dtype=torch.float)
        model.net.shift_flow=self.x.new_tensor(SHIFT,dtype=torch.float)
        side=torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(4):fast(model,self.x)
        torch.cuda.current_stream().wait_stream(side)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):self.outputs=fast(model,self.x)
    def __call__(self,x):
        self.x.copy_(x)
        self.graph.replay()
        return self.outputs

def predictor(path,*,optimized=True):
    info=json.loads(path.read_bytes())
    for k,filename in [('cheap','rank.student.pt'),('heavy','retry.hybrid.pt')]:
        if info[k]!=filename or sha(LAB/info[k])!=info[k+'_sha']:
            raise ValueError('Dependencies changed')
    threshold=float(info['threshold'])
    if not np.isfinite(threshold) or threshold<0:raise ValueError('Invalid route threshold')
    net=load(LAB/info['heavy'])
    quick=student(LAB/info['cheap'])
    qwen=encoder('cuda')
    proj=projection()
    graph=FastGraph(quick) if optimized else None
    @torch.inference_mode()
    def predict(path):
        with Image.open(path) as im:
            arr=np.array(im.resize((384,216),Image.Resampling.BILINEAR)) if optimized and im.mode=='RGB' else small(im)
            x=torch.from_numpy(arr)[None].cuda()
            xy,margin,path16=graph(x) if graph else fast(quick,x)
            current=shrink(x)
            use=bool(gate(xy,margin,threshold))
            if use and len(net.recent)>=2:
                past=torch.cat([a for a,b in net.recent])
                use=int((same(current,past)<net.cycle_threshold).sum())<2
            if use:
                net.prev=current
                net.recent=(net.recent+[(current,xy.clone())])[-6:]
                predict.fast+=1
                return steady_click(path16[0].cpu().numpy())
            q=project(qwen([read_rgb(im)]),proj).half()
            return steady_click(net.sample(x,q)[0].cpu().numpy())
    predict.fast=0
    predict.low_latency=optimized
    predict.reset=net.reset
    predict.weights=sha(path)
    return predict

def run():
    setup()
    ck=LAB/'switch.policy.json'
    info=dict(cheap='rank.student.pt',heavy='retry.hybrid.pt')
    for k in ['cheap','heavy']:info[k+'_sha']=sha(LAB/info[k])
    net=load(LAB/info['heavy'])
    quick=student(LAB/info['cheap'])
    val=test('val',net,quick,[0,.25,.5,1,1.5,2,3])
    print(val,flush=True)
    safe=[k for k,v in val.items() if v['foreign']==0 and v['rejected']==0 and v['hit']>=v['baseline']]
    if not safe:raise RuntimeError('No safe gate')
    key=max(safe,key=lambda k:val[k]['hit']+.01*val[k]['routed'])
    info.update(threshold=float(key))
    write(ck,info)
    hold=test('test',net,quick,[key])
    print('selected',key,hold,flush=True)
    out=dict(sha=sha(ck),val=val,test=hold)
    write(LAB/'switch.json',out)
    del net,quick
    torch.cuda.empty_cache()
    model=predictor(ck,optimized=False)
    timing={True:[],False:[]}
    ok=0
    prev=None
    for r in sorted(read('val'),key=lambda r:r['image']):
        p=DATA/r['image']
        if p.parent!=prev:model.reset()
        prev=p.parent
        count=model.fast
        start=time.perf_counter()
        a=model(p)
        timing[model.fast>count].append((time.perf_counter()-start)*1e3)
        y=endpoints(torch.tensor([r['action']])).numpy()
        hit,valid=summary(a[None],y)
        if not valid[0]:raise ValueError('Invalid path')
        ok+=int(hit[0])
    out['sequential']=dict(hit=ok,fast=model.fast,ms={k:dict(n=len(v),median=float(np.median(v)),mean=float(np.mean(v)))
                                  for k,v in [('fast',timing[True]),('heavy',timing[False]),('all',timing[True]+timing[False])]})
    print(out['sequential'],flush=True)
    write(LAB/'switch.json',out)

if __name__=='__main__':run()
