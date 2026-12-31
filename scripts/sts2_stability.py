"""Compare adjacent pre-action video frames. Actor is reset per still, no state input."""
import csv,json,math,bisect
from pathlib import Path
import torch
from sts2_online_env import OUT,RUN,write
from sts2_online_policy import Actor
from sts2_visual_margin import MemoryRank

def examples(folder):
    report=json.loads((folder/'film-result.json').read_bytes())
    receipts=folder/report.get('receipts','receipts')
    frames=[(int(r[1]),int(r[0])) for r in csv.reader((folder/'video/frames.csv').read_text().splitlines())]
    for env in sorted(receipts.glob('*.env')):
        snapshot=json.loads(env.read_bytes())
        if 'NEndTurnButton' not in snapshot['signature']:continue
        events=list(csv.reader(env.with_suffix('.csv').read_text().splitlines()))
        down,up=[r for r in events if r[1] in ('down','up')]
        pos=tuple(map(float,down[2:4]+up[2:4]))
        last=bisect.bisect_left(frames,(int(events[0][0]),))
        nearby=frames[max(0,last-4):last]
        if len(nearby)!=4 or int(events[0][0])-nearby[0][0]>1000000:continue
        yield int(env.stem),pos,[folder/'video'/f'{i:06}.jpg' for t,i in nearby]

def distance(a,b):
    return max(math.dist(a[:2],b[:2]),math.dist(a[2:],b[2:]))

def measure(actor,path):
    actor.reset()
    fast=actor.fast
    _,sample=actor.act(path)
    if sample is None:return None
    _,f,_,lp,idx=sample
    points=((f[0,:,-4:]+1)*torch.tensor([960,540,960,540])).tolist()
    return dict(xy=points[int(idx)],margin=float(lp.topk(2).values.diff().abs().item()),
        fast=actor.fast!=fast,points=points,prob=lp.exp()[0].tolist())

def summarize(rows):
    records=[]
    for r in rows:
        views=r['views']
        if not all(views):continue
        ref=r['pos']
        medoid=max(views,key=lambda u:sum(distance(u['xy'],v['xy'])<64 for v in views))
        def support(u):
            return sum(prob for v in views for p,prob in zip(v['points'],v['prob']) if distance(u['xy'],p)<64)
        winner=max(views,key=support)
        records.append(dict(latest=distance(views[-1]['xy'],ref)<64,
            best=any(distance(v['xy'],ref)<64 for v in views),
            majority=distance(medoid['xy'],ref)<64,pooled=distance(winner['xy'],ref)<64,
            unstable=any(distance(v['xy'],views[-1]['xy'])>=64 for v in views),
            route=len(set(v['fast'] for v in views))>1))
    return dict(n=len(records),skipped=len(rows)-len(records),
        **{k:sum(t[k] for t in records) for k in records[0]}) if records else {}

def run():
    torch.set_num_threads(2)
    if torch.cuda.mem_get_info()[0]<6_000_000_000:raise RuntimeError('GPU busy')
    torch.cuda.set_per_process_memory_fraction(.43)
    model=Actor()
    old=torch.load(OUT/'boss-04446C2577D.pt',map_location='cpu',weights_only=True)
    model.head.load_state_dict(old['head'])
    model.rank_memory=MemoryRank(old['state'].get('accepted_visual'))
    report={}
    for tag,session in [('death','10b8bdd10b1f40fa9611df4560bf93db'),('win','73f01a06d43c4d2eae55f4f6ee4abd72')]:
        rows=[]
        for i,goal,paths in examples(RUN/session):
            views=[measure(model,p) for p in paths]
            threshold=model.threshold
            model.threshold=float('inf')
            heavy=[measure(model,p) if v and v['fast'] else v for p,v in zip(paths,views)]
            model.threshold=threshold
            rows.append(dict(i=i,pos=goal,views=views,heavy=heavy))
        report[tag]=dict(summary=summarize(rows),heavy=summarize([dict(r,views=r['heavy']) for r in rows]),data=rows)
        print(tag,report[tag]['summary'],report[tag]['heavy'],flush=True)
        write(OUT/'boss-stability.json',report)
if __name__=='__main__':run()
