"""Select a blend only on validation. No game metadata at prediction time."""
import json
import numpy as np
import torch
from sts2_ground_cache import BASE,DATA,atomic
from sts2_hand_attention import selected as hard,validation_data
from sts2_distill import selected as soft
from sts2_enemy import selected as enemy_head
from sts2_spatial_flow import denorm
from sts2_mouse_infer import decode,steady_click
from sts2_spatial_eval import scores

WORK=BASE/'blend'
WORK.mkdir(exist_ok=True)


class Blend:
    def __init__(self,weight):
        self.hard=hard()
        self.soft=soft()
        if not torch.equal(self.hard.loc,self.soft.loc):raise ValueError('Slot positions changed')
        self.weight=weight

    @torch.inference_mode()
    def sample(self,x,steps=16,enemy=None):
        h,n,p,k,c,e,pos=self.hard.visual(x)
        # Keep both distributions aligned to the baseline hand geometry.
        _,_,p2,k2,_,_,_=self.soft.visual(x,n.argmax(1))
        i=torch.arange(len(x),device=x.device)
        j=torch.lerp(p.softmax(1),p2.softmax(1),self.weight).argmax(1)
        target=torch.lerp(k[i,j],k2[i,j],self.weight).argmax(1)
        destination=enemy.predict(x)
        up=torch.where(target[:,None].bool(),destination,self.hard.play)
        goal=self.hard.goal(pos[i,j],up)
        y=torch.zeros_like(goal)
        for s in range(steps):
            y=y+self.hard.flow(y,y.new_full((len(y),1),s/steps),goal,h)/steps
        return denorm(y.reshape(-1,32,4))


def evaluate(net,enemy,name,weights):
    rows,x,mask,_=validation_data(name)
    existing=list(map(json.loads,(BASE/'focus'/f'pred-{name}.jsonl').read_bytes().splitlines()))
    assert [r['image'] for r in rows]==[r['image'] for r in existing]
    prev=np.stack([r['action'] for r in existing])
    results=[]
    for w in weights:
        net.weight=w
        pred=prev.copy()
        pred[mask]=torch.cat([net.sample(a,enemy=enemy) for a in x.split(48)]).cpu().numpy()
        pred=np.stack([steady_click(a) for a in pred])
        if w==0 and not np.allclose(pred,prev,atol=1e-5):raise ValueError('Baseline drift')
        m=scores(rows,pred)
        rejected=sum('rejected' in decode(a,[0,0,1920,1080]) for a in pred)
        value=m['drag']['both_32px']+m['drag']['both_64px']-rejected
        item=dict(weight=w,score=value,metrics=m,rejected=rejected)
        results.append(item)
        print(name,w,round(value,4),m['all']['both_64px'],m['drag']['both_64px'],rejected,flush=True)
        if name=='test' or value>=max(r['score'] for r in results):
            if name=='test' or w==max(results,key=lambda a:a['score'])['weight']:
                atomic(WORK/f'pred-{name}.jsonl',''.join(json.dumps(dict(image=r['image'],action=a.tolist()),
                       allow_nan=False)+'\n' for r,a in zip(rows,pred,strict=True)))
    atomic(WORK/f'eval-{name}.json',json.dumps(results,indent=2))
    return max(results,key=lambda r:r['score'])['weight']


def selected():
    return Blend(json.loads((WORK/'selection.json').read_bytes())['weight'])


if __name__=='__main__':
    torch.set_num_threads(2)
    model=Blend(0.)
    enemy=enemy_head()
    w=evaluate(model,enemy,'val',[0.,.25,.5,.75,1.])
    atomic(WORK/'selection.json',json.dumps(dict(weight=w)))
    if w:evaluate(model,enemy,'test',[w])
