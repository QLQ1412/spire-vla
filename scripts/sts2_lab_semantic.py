"""Offline counterfactual labels for play-card and end-turn proposals."""
import json,torch
from sts2_lab import LAB,read,setup,stream,teacher,write,sha,ROOT
from sts2_unified_cache import DATA
from sts2_decision import decode,Decision,Verb,Table
from sts2_execution import resolve

def category(d,a):
    if a[0]==Verb.END_TURN:return ('end',)
    c=d.frame.table(Table.CARDS)[a[3]]
    var=d.frame.table(Table.VARS)[c[20]:c[20]+c[21],2:]
    return tuple(c[4:20]),tuple(c[21:]),var.tobytes(),int(a[4])

def semantic(name):
    path=LAB/(name+'-semantic.pt')
    sig=sha(ROOT/('act1-'+name+'.jsonl'))
    if path.is_file():
        obj=torch.load(path,map_location='cpu',weights_only=True)
        if obj['manifest']==sig:return obj['targets'].cuda()
    rows=read(name)
    # down, up, cmd match, same card stats/target, action probability ratio, hand identity.
    data=torch.zeros(len(rows),64,8)
    n=skipped=0
    for i,r in enumerate(rows):
        f=DATA/r['image']
        command=f.with_suffix('.cmd').read_text().split()[1:]
        if not command[0].startswith(('hand:','NEndTurnButton:')):continue
        if not f.with_suffix('.decision').exists():
            skipped+=1
            continue
        payload=json.loads(f.with_suffix('.decision').read_bytes())
        d=decode(payload)
        lines=f.with_suffix('.state').read_text().splitlines()
        pts={k:[int(x)/1920,int(y)/1080] for k,x,y in (s.split() for s in lines[1:] if len(s.split())==3)}
        if d.verb not in ('PLAY_CARD','END_TURN') or resolve(d,lines)!=' '.join(command):
            skipped+=1
            continue
        high=max(payload['probabilities'])
        goal=category(d,d.action)
        actions=[]
        for a,p in zip(d.frame.actions,payload['probabilities'],strict=True):
            v=Verb(int(a[0]))
            if v not in (Verb.PLAY_CARD,Verb.END_TURN):continue
            key=resolve(Decision(d.frame,a,v.name,d.floor),lines)
            if not key:continue
            keys=key.split()
            actions.append([*pts[keys[0]],*pts[keys[-1]],int(keys==command),int(category(d,a)==goal),p/high,
                            int(keys[0].split(':')[-1]==command[0].split(':')[-1])])
        if not any(t[4] for t in actions):raise ValueError('Missing top action')
        data[i,:len(actions)]=torch.tensor(actions)
        n+=1
    print('split',name,n,'skipped',skipped,flush=True)
    torch.save(dict(targets=data,manifest=sig),path)
    return data.cuda()

def values(pts,ann):
    # Radius 64 at both endpoints, break overlaps with nearest pair.
    delta=(pts[:,:,None]-ann[:,None,:,:4]).reshape(len(pts),pts.shape[1],ann.shape[1],2,2)
    d=(delta*pts.new_tensor([1920,1080])).norm(dim=-1).amax(-1)
    dist,idx=d.masked_fill(ann[:,None,:,0]<=0,1e4).min(-1)
    tag=ann.gather(1,idx[:,:,None].expand(-1,-1,8))
    return torch.cat([(dist<=64).float().unsqueeze(-1),tag[:,:,4:]*(dist<=64).unsqueeze(-1)],-1)

def stats(pts,ann):
    valid=ann[:,0,0]>0
    play=valid&((ann[:,:,4]*(ann[:,:,1]-ann[:,:,3]).abs()).sum(1)>.10)
    score=values(pts,ann)
    result={}
    for label,m in [('drag',play),('end',valid&~play)]:
        x=score[m].amax(1)
        result[label]=dict(n=int(m.sum()),supported=int(x[:,0].sum()),exact=int(x[:,1].sum()),
            equivalent=int(x[:,2].sum()),relative=round(float(x[:,3].mean()),4),same_name=int(x[:,4].sum()))
    return result

@torch.inference_mode()
def run():
    from sts2_lab_runtime import load
    from sts2_lab_rank import propose
    setup()
    report={}
    for name in ['val','test','train']:
        ann=semantic(name)
        if name=='train':continue
        report[name]={}
        for method in ['qwen','rank']:
            model=teacher() if method=='qwen' else load(LAB/'rank.student.pt')
            results=[]
            for x,q,y in stream(name):
                for a,b in zip(x.split(16),q.split(16)):
                    features=propose(model if method=='qwen' else model.net,a.cuda(),b.cuda() if method=='qwen' else None)
                    xy=features[1]
                    if method=='rank':
                        index=(features[2]+model.amount*model.judge(*features)).argsort(1,descending=True)
                        xy=xy.gather(1,index[:,:,None].expand(-1,-1,4))
                    results.append(xy)
            allxy=torch.cat(results)
            report[name][method]={str(k):stats(allxy[:,:k],ann) for k in [1,5]}
            print(name,method,report[name][method],flush=True)
            write(LAB/'semantic.json',report)

if __name__=='__main__':run()
