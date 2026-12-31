"""Frozen vision ranking, before any in-game policy intervention."""
import json,torch
from sts2_risk_select import load,TRIALS
from sts2_threat_rank import models,collect,evaluate,inputs
from sts2_online_env import write
from sts2_lab import LAB,stream
from sts2_bbm import directed

@torch.inference_mode()
def table(name,nets,eff):
    scores,allow,v,hand,label=collect(name,nets[0],eff)
    features=torch.cat([row[1] for row in torch.load(LAB/'bbm'/(name+'.pt'),weights_only=True,map_location='cpu')['data'].values()]).cuda()
    x=torch.cat([a for a,q,y in stream(name)]).cuda()
    hp=[v[1]]
    for net in nets[1:]:
        hp.append(torch.cat([inputs(net,eff,a,b)[1] for a,b in zip(x.split(64),features.split(64))]))
    hp=torch.stack(hp)
    best=scores.argmax(1,keepdim=True)
    kind=directed(features)
    base=hp.gather(2,best[None].expand(len(nets),-1,-1))
    gain=base-hp
    damage=v[2]-v[2].gather(1,best)
    def score(value,mask,w):
        return evaluate((scores,allow&mask,(v[0],-value,v[2],v[3]),hand,label),0,w)
    out={'unchanged':score(gain.mean(0),allow,0)}
    for scale in (.075,.15,.25):
        for mode,mask in [('any',allow),('same_gesture',kind==kind.gather(1,best))]:
            out[f'{mode}-{scale}']=score(gain.mean(0)+.15*damage,mask,scale)
            # Use the least optimistic of three estimates. Keep the current top eligible.
            safe=(gain.min(0).values>=1)&(damage>=-1)
            safe.scatter_(1,best,True)
            out[f'consensus-{mode}-{scale}']=score(gain.min(0).values,mask&safe,scale)
    return out

def main():
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.24)
    names=json.loads((TRIALS/'selection.json').read_bytes())['members']
    nets=[load(name,'cuda') for name in names]
    _,eff=models()
    val=table('val',nets,eff)
    def objective(key):
        row=val[key]
        return (row['correct']+2*row['valid']-row['outside'],-row['changed'],row['relative'])
    best=max(val,key=objective)
    print('val',best,val[best],flush=True)
    test=table('test',nets,eff)
    print('test',test['unchanged'],test[best],flush=True)
    write(TRIALS/'rank.json',dict(val=val,selected=best,test=test))
if __name__=='__main__':main()
