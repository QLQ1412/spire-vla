"""Independent offline evaluation of the learned damage/block models on real proposals."""
import torch,json,time
from sts2_turn_net import Effects
from sts2_threat import Threat,ROOT
from sts2_lab import LAB,stream
from sts2_lab_semantic import semantic,values
from sts2_bbm import gestures

def models():
    net=Threat().cuda().eval()
    net.load_state_dict(torch.load(ROOT/'threat.pt',weights_only=True,map_location='cpu'))
    eff=Effects('joint').cuda().eval()
    eff.load_state_dict(torch.load(ROOT/'joint.pt',weights_only=True,map_location='cpu')['model'])
    return net,eff

@torch.no_grad()
def inputs(net,eff,x,f):
    xy=(f[:,:,-4:]+1)/2
    a,b,c=net(x,xy)
    risk,hp=net.estimate((a,b,c))
    benefits=eff(x,xy).sigmoid()
    damage=20*benefits[:,:,3]
    shield=c.softmax(-1)@net.levels
    return risk,hp,damage,shield

def utility(risk,hp,damage,shield,ratio):
    # A directed attack and mitigation have different opportunity costs.
    return ratio*damage-hp

def rerank(allow,scores,v,w):
    top=scores.argmax(1,keepdim=True)
    delta=(v-v.gather(1,top))*w
    delta=delta.clamp(-1.0,1.0)
    eligible=allow&allow.gather(1,top)
    return scores+delta.masked_fill(~eligible,0)

@torch.no_grad()
def collect(split,net,eff):
    z=torch.load(LAB/'bbm'/(split+'.pt'),map_location='cpu',weights_only=True)['data']
    _,f,p,d=[a.cuda() for a in map(torch.cat,zip(*(z[i] for i in range(len(z)))))]
    x=torch.cat([a for a,q,y in stream(split)]).cuda()
    vision=list(map(torch.cat,zip(*(inputs(net,eff,a,b) for a,b in zip(x.split(64),f.split(64))))))
    allow=gestures(f)&(p>-100)
    ann=semantic(split)
    hand=(ann[:,0,0]>0)&((ann[:,:,4]*(ann[:,:,1]-ann[:,:,3]).abs()).sum(1)>.1)
    label=values((f[:,:,-4:]+1)/2,ann)
    return p+d,allow,vision,hand,label

def evaluate(data,ratio,w):
    scores,allow,v,hand,label=data
    value=utility(*v,ratio)
    a=scores.argmax(1)
    b=rerank(allow,scores,value,w).argmax(1)
    ix=torch.arange(len(a),device=a.device)
    old=label[ix,a]
    now=label[ix,b]
    return dict(ratio=ratio,w=w,changed=int((hand&(a!=b)).sum()),
        fixed=int(((now[:,2]>old[:,2])&hand).sum()),harmed=int(((now[:,2]<old[:,2])&hand).sum()),
        correct=int(now[hand,2].sum()),valid=int(now[hand,0].sum()),outside=int(((a!=b)&~hand).sum()),
        relative=float(now[hand,3].mean()))

def run():
    torch.set_num_threads(2)
    net,eff=models()
    val=collect('val',net,eff)
    config=[(r,w) for r in [0,.15,.3,.5,.8] for w in [.075,.15,.25,.5]]
    result=[evaluate(val,r,w) for r,w in config]
    best=max(result,key=lambda m:(m['correct']+2*m['valid']-m['outside'],m['relative'],-m['changed']))
    print('val',evaluate(val,0,0),best)
    test=collect('test',net,eff)
    summary=dict(history=result,val=best,baseline=evaluate(test,0,0),
        risk_only=evaluate(test,0,.15),selected=evaluate(test,best['ratio'],best['w']))
    print('test',summary['baseline'],summary['risk_only'],summary['selected'])
    (ROOT/'rank.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':run()
