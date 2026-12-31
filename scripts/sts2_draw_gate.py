"""Keep the original slot choice unless the draw specialist confidently plays a draw card."""
import json
import numpy as np
import torch
from sts2_draw_train import WORK,selected,baseline,test_data,measure,enemy_head,atomic


class Gate(torch.nn.Module):
    def __init__(self,threshold):
        super().__init__()
        self.base=baseline()
        self.draw=selected()
        self.threshold=threshold
        samples=json.loads((WORK/'train.json').read_bytes())['cards']
        names=torch.load(WORK/'targets.pt',weights_only=True,map_location='cpu')['labels']['names']
        self.ids=torch.tensor([names[n] for n,c in samples.items() if c>=10],device='cuda')

    @torch.inference_mode()
    def sample(self,x,steps=16,enemy=None):
        _,count,pick,kind,card,_,_=self.draw.visual(x)
        j=pick.argmax(1)
        i=torch.arange(len(j),device=j.device)
        confidence=card[i,j].softmax(-1)[:,self.ids].sum(1)*pick.softmax(-1)[i,j]
        use=confidence>=self.threshold
        orig=self.base.sample(x,steps,enemy)
        if use.any():
            orig[use]=self.draw.sample(x[use],steps,enemy)
        return orig


def load():
    return Gate(json.loads((WORK/'gate.json').read_bytes())['threshold'])


if __name__=='__main__':
    torch.set_num_threads(2)
    net=Gate(.5)
    enemy=enemy_head()
    val=test_data('val')
    results=[]
    for t in [.15,.3,.45,.6,.75,.9,1.1]:
        net.threshold=t
        m,_=measure(net,enemy,val)
        print(t,m['base'],m['draw'],m['combined'],flush=True)
        results.append(dict(threshold=t,**m))
    chosen=max(results,key=lambda r:(r['score'],r['base'],r['threshold']))
    net.threshold=chosen['threshold']
    atomic(WORK/'gate.json',json.dumps(dict(threshold=net.threshold,validation=results),indent=2))
    test=test_data('test')
    stats,pred=measure(net,enemy,test)
    print('selected',net.threshold,stats,flush=True)
    atomic(WORK/'gate-test.json',json.dumps(stats,indent=2))
    atomic(WORK/'pred-gate.jsonl',''.join(json.dumps(dict(image=r['image'],action=a.tolist()),
           allow_nan=False)+'\n' for r,a in zip(test[0],pred,strict=True)))
