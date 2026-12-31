"""Single-screen routing thresholds on frozen video and offline action examples."""
import torch,json
from PIL import Image
from sts2_online_policy import Delta,student,LAB,distribution
from sts2_lab_rank import propose
from sts2_lab_switch import gate,test,load,small
from sts2_stability import examples,summarize,OUT,RUN,write
from sts2_visual_margin import MemoryRank
from torch.nn import functional as F

GRID=(0,.05,.1,.15,.2,.25,.35,.5,.75,1.,2.,100.)

def kind(pt):
    return 'click' if pt[1]-pt[3]<216 else 'right' if pt[2]>1150 else 'center'

@torch.no_grad()
def fast_views(net,head,mem,paths):
    images=[]
    for p in paths:
        with Image.open(p) as im:images.append(torch.from_numpy(small(im)))
    inputs=propose(net.net,torch.stack(images).cuda(),None)
    h,xy,p,z,_=inputs
    p=p+net.amount*net.judge(*inputs)
    top=p.topk(2,1)
    margin=top.values[:,0]-top.values[:,1]
    allow=gate(xy[torch.arange(len(paths)),top.indices[:,0]],margin,0.)
    f=torch.cat([F.layer_norm(z,(96,)),xy*2-1],-1)
    p=p-p.amax(1,keepdim=True)
    p=p.masked_fill(~((xy[:,:,1]>=.12)&(xy[:,:,3]>=.12)&(p>=-5.5)),-1e4)
    out=[]
    for i in range(len(paths)):
        a,b,c=h[i:i+1],f[i:i+1],p[i:i+1]
        mem.reset()
        c=mem(a,b,c,head(a,b))
        prob=distribution(head,a,b,c).exp()[0]
        points=(xy[i]*xy.new_tensor([1920,1080,1920,1080])).tolist()
        out.append(dict(xy=points[int(prob.argmax())],points=points,prob=prob.tolist(),fast=True,
                        gate=float(margin[i]) if allow[i] and c.max()>-100 else -1))
    return out

def analyze(rows,threshold):
    views=[dict(r,views=[a if a['gate']>=threshold else b for a,b in zip(r['student'],r['heavy'])]) for r in rows]
    out=summarize(views)
    out['kind_changes']=sum(len(set(kind(p['xy']) for p in r['views']))>1 for r in views)
    out['fast']=sum(p['fast'] for r in views for p in r['views'])
    return out

def main():
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.34)
    net=student(LAB/'rank.student.pt')
    old=torch.load(OUT/'boss-04446C2577D.pt',map_location='cpu',weights_only=True)
    head=Delta().cuda()
    head.load_state_dict(old['head'])
    mem=MemoryRank(old['state'].get('accepted_visual'))
    data=json.loads((OUT/'boss-stability.json').read_bytes())
    report={}
    for tag,session in [('death','10b8bdd10b1f40fa9611df4560bf93db'),('win','73f01a06d43c4d2eae55f4f6ee4abd72')]:
        rows=data[tag]['data']
        for r,(i,goal,paths) in zip(rows,examples(RUN/session),strict=True):
            assert r['i']==i
            r['student']=fast_views(net,head,mem,paths)
        report[tag]={str(w):analyze(rows,w) for w in GRID}
    heavy=load(LAB/'retry.hybrid.pt')
    for split in ('val','test'):report[split]=test(split,heavy,net,GRID)
    for w in map(str,GRID):
        print(w,*[report[k][w]['kind_changes'] for k in ('death','win')],
              *[report[k][w]['hit'] for k in ('val','test')],report['test'][w]['routed'])
    write(OUT/'routing-study.json',report)
if __name__=='__main__':main()
