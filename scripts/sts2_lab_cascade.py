"""Would sending uncertain small-model actions back to the frozen Qwen policy help?"""
import json,torch,numpy as np
from sts2_lab import setup,teacher,data,LAB,measure,write
from sts2_lab_temporal import inputs,load,integrate,steady_click,decode
from sts2_unified import endpoints

@torch.no_grad()
def score(policy,base,split):
    h,last,local,xy,raw,prior,y,event,rev=inputs(policy.base,policy.risk,split)
    merit=prior+torch.nn.functional.softplus(policy.change(h,last,local,xy))
    pair=merit.topk(2,dim=1).values
    margin=(pair[:,0]-pair[:,1]).cpu().numpy()
    ix=merit.argmax(1)
    pred=torch.cat([integrate(policy.base.net,h[j],xy[j,ix[j]],16) for j in torch.arange(len(h)).split(128)])
    p=np.stack([steady_click(a) for a in pred.cpu().numpy()])
    ref=measure(base,data(split))[1]
    def hit(a):
        down=(a[:,:,2]>=.5).argmax(1)
        pts=np.stack([a[np.arange(len(a)),down,:2],a[:,-1,:2]],axis=1)
        good=np.array(['rejected' not in decode(row,(0,0,1920,1080)) for row in a])
        return (np.linalg.norm((pts-endpoints(y).cpu().numpy().reshape(-1,2,2))*[1920,1080],axis=-1).max(1)<=64)&good
    return margin,hit(p),hit(ref)

def evaluate(values,threshold):
    margin,h,r=values
    low=margin<threshold
    return dict(threshold=float(threshold),sent=int(low.sum()),n=len(h),
        rescued=int((low&~h&r).sum()),lost=int((low&h&~r).sum()),hit=int(np.where(low,r,h).sum()))

def run():
    setup()
    policy=load(LAB/'temporal.student.pt')
    base=teacher()
    val=score(policy,base,'val')
    grid=[0.,*[float(np.quantile(val[0],q)) for q in [.01,.025,.05,.1,.2,.4]]]
    choices=[evaluate(val,t) for t in grid]
    win=max(choices,key=lambda x:(x['hit'],-x['sent']))
    print('val',choices,flush=True)
    test=score(policy,base,'test')
    report=dict(val=choices,chosen=win,test=evaluate(test,win['threshold']),
        test_grid=[evaluate(test,t) for t in grid],union=int((test[1]|test[2]).sum()))
    write(LAB/'cascade.json',report)
    print(report['test'],flush=True)

if __name__=='__main__':run()
