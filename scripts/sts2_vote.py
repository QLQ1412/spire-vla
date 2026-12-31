"""Fixed equal-vote hand ensemble. Share the original flow and enemy estimator."""
import json
import numpy as np
import torch
from sts2_ground_cache import BASE,atomic
from sts2_hand_attention import selected as hard,validation_data
from sts2_ground_eval import selected as conv
from sts2_distill import selected as soft
from sts2_enemy import selected as enemy_head
from sts2_spatial_flow import denorm
from sts2_mouse_infer import decode,steady_click
from sts2_spatial_eval import scores

WORK=BASE/'vote'
WORK.mkdir(exist_ok=True)


class Vote:
    def __init__(self):
        self.heads=[hard(),conv(),soft()]
        self.main=self.heads[0]
        for net in self.heads:
            if not torch.equal(self.main.loc,net.loc):raise ValueError('Slot positions changed')

    @torch.inference_mode()
    def sample(self,x,steps=16,enemy=None):
        h,n,p,k,c,e,pos=self.main.visual(x)
        outputs=[net.visual(x,n.argmax(1)) for net in self.heads[1:]]
        picks=torch.stack([p]+[a[2] for a in outputs]).softmax(-1).mean(0)
        types=torch.stack([k]+[a[3] for a in outputs]).softmax(-1).mean(0)
        i=torch.arange(len(x),device=x.device)
        j=picks.argmax(1)
        target=types[i,j].argmax(1)
        up=torch.where(target[:,None].bool(),enemy.predict(x),self.main.play)
        goal=self.main.goal(pos[i,j],up)
        y=torch.zeros_like(goal)
        for s in range(steps):
            y=y+self.main.flow(y,y.new_full((len(y),1),s/steps),goal,h)/steps
        return denorm(y.reshape(-1,32,4))


def evaluate(net,enemy,name):
    rows,x,mask,_=validation_data(name)
    existing=list(map(json.loads,(BASE/'focus'/f'pred-{name}.jsonl').read_bytes().splitlines()))
    assert [r['image'] for r in rows]==[r['image'] for r in existing]
    pred=np.stack([r['action'] for r in existing])
    pred[mask]=torch.cat([net.sample(a,enemy=enemy) for a in x.split(48)]).cpu().numpy()
    pred=np.stack([steady_click(a) for a in pred])
    m=scores(rows,pred)
    rejected=sum('rejected' in decode(a,[0,0,1920,1080]) for a in pred)
    print(name,m['all']['both_64px'],m['drag']['both_64px'],rejected,flush=True)
    atomic(WORK/f'pred-{name}.jsonl',''.join(json.dumps(dict(image=r['image'],action=a.tolist()),
           allow_nan=False)+'\n' for r,a in zip(rows,pred,strict=True)))
    atomic(WORK/f'eval-{name}.json',json.dumps(dict(metrics=m,rejected=rejected),indent=2))


if __name__=='__main__':
    torch.set_num_threads(2)
    model=Vote()
    enemy=enemy_head()
    for split in ['val','test']:evaluate(model,enemy,split)
