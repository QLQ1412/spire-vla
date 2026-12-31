"""Chronological shadow evaluation. Read labels only after collecting proposals."""
import argparse,json,time
from pathlib import Path
import torch
from sts2_lab import LAB,read,sha
from sts2_online_policy import Actor
from sts2_online_env import OUT
from sts2_unified_cache import DATA
from sts2_lab_semantic import semantic,values

ROOT=LAB/'bbm'
ROOT.mkdir(exist_ok=True)
def collect(split):
    class Capture:
        def reset(self):self.row=None
        def __call__(self,path,h,f,p,d):
            self.row=tuple(a.cpu() for a in (h,f,p,d))
            return p
    cap=Capture()
    net=Actor(cap)
    snapshot=ROOT/'frozen-head.pt'
    if not snapshot.exists():
        head=torch.load(OUT/'state.pt',map_location='cpu',weights_only=True)['head']
        torch.save(head,snapshot)
    net.head.load_state_dict(torch.load(snapshot,map_location='cpu',weights_only=True))
    data={}
    last=None
    for i,row in sorted(enumerate(read(split)),key=lambda t:t[1]['image']):
        path=DATA/row['image']
        if last!=path.parent:net.reset()
        last=path.parent
        cap.row=None
        raw,_=net.act(path)
        data[i]=cap.row if raw is not None else None
        if len(data)%200==0:print(split,len(data),flush=True)
    torch.save(dict(data=data,head=sha(snapshot),manifest=sha(LAB.parent/f'act1-{split}.jsonl')),ROOT/(split+'.pt'))
    print(split,len(data),'rejected',sum(t is None for t in data.values()),flush=True)

def evaluate(split,planner,carry=False):
    from sts2_bbm import Advisor,Episodes,gestures
    from sts2_lab_temporal import predecessor
    rows=read(split)
    if carry:
        from sts2_lab import stream
        scenes=torch.cat([torch.nn.functional.avg_pool2d(x[:,32:128].permute(0,3,1,2).float(),16)
                          for x,_,_ in stream(split)])
    prev=predecessor(rows).cpu().tolist()
    obj=torch.load(ROOT/(split+'.pt'),weights_only=True,map_location='cpu')
    assert obj['manifest']==sha(LAB.parent/f'act1-{split}.jsonl') and obj['head']==sha(ROOT/'frozen-head.pt')
    ann=semantic(split).cpu()
    data=obj['data']
    allxy=torch.cat([(data[i][1][:,:,-4:]+1)/2 if data[i] else torch.zeros(1,5,4) for i in range(len(rows))])
    labels=values(allxy,ann)
    valid=ann[:,0,0]>0
    hand=valid&((ann[:,:,4]*(ann[:,:,1]-ann[:,:,3]).abs()).sum(1)>.10)
    memory=Episodes()
    long=Advisor(memory,shadow=False)
    slow=Advisor(Episodes(),planner,shadow=False)
    prev_id=None
    result={k:dict(correct=0,valid=0,changed=0,fixed=0,harmed=0,invalidated=0,outside_hand=0)
            for k in ['base','qwen','memory_proxy']}
    planner.ms.clear()
    timing=[]
    reuse=bridged=0
    votes=[]
    for i,row in data.items():
        if prev[i]!=prev_id or row is None:slow.reset()
        prev_id=i
        if row is None:continue
        path=DATA/rows[i]['image']
        h,f,p,d=row
        start=time.perf_counter()
        recall=long(path,h,f,p,d)
        timing.append(1000*(time.perf_counter()-start))
        n=len(planner.ms)
        tactical=slow(path,h,f,p,d,scenes[i] if carry else None)
        if len(planner.ms)>n:votes.append(planner.vote.tolist())
        elif not torch.equal(p,tactical):
            reuse+=1
            bridged+=int(planner.bridged)
        top=int((p+d).argmax())
        for k,prior in zip(result,(p,tactical,recall)):
            j=int((prior+d).argmax())
            t=result[k]
            if not hand[i]:
                t['outside_hand']+=int(j!=top)
                continue
            baseline,now=labels[i,top],labels[i,j]
            t['changed']+=int(j!=top)
            t['correct']+=int(now[2])
            t['valid']+=int(now[0])
            t['fixed']+=int(now[2]>baseline[2])
            t['harmed']+=int(now[2]<baseline[2])
            t['invalidated']+=int(now[0]<baseline[0])
        # Oracle proxy only for checking retrieval. Never persist it or train on it.
        allow=gestures(f)[0]&(p[0]>-100)&(labels[i,:,0]>0)
        if hand[i] and allow[top]:
            alt=allow&(labels[i,:,2]!=labels[i,top,2])
            if alt.any():
                j=int((p+d).masked_fill(~alt,-1e4).argmax())
                pair=[(h,f,p,None,torch.tensor([a])) for a in (top,j)]
                memory.learn([[pair[0]],[pair[1]]],[float(labels[i,a,2]) for a in (top,j)])
    ms=planner.ms
    stats=dict(frames=len(rows),hand=int(hand.sum()),results=result,memory_pairs=len(memory),
        memory=long.counts,memory_ms=sum(timing)/len(timing),qwen=slow.counts,reused=reuse,
        votes=len(ms),avg_vote=round(sum(ms)/max(len(ms),1),2),first_ms=ms[:1],
        median_ms=float(torch.tensor(ms).median()) if ms else None,avg_per_frame_ms=sum(ms)/len(rows),
        preference=torch.tensor(votes).mean(0).tolist() if votes else None,
        peak_mb=torch.cuda.max_memory_allocated()/2**20,head=obj['head'],manifest=obj['manifest'])
    stats.update(carry=carry,reused_after_click=bridged)
    print(split,stats,flush=True)
    (ROOT/(split+('-carry' if carry else '')+'.json')).write_text(json.dumps(stats,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['collect','eval'])
    parser.add_argument('--carry',action='store_true')
    parser.add_argument('splits',nargs='+',choices=['val','test'])
    args=parser.parse_args()
    torch.set_num_threads(2)
    if args.mode=='eval':
        from sts2_bbm import Planner
        planner=Planner()
    for split in args.splits:
        if args.mode=='collect':collect(split)
        else:evaluate(split,planner,args.carry)
