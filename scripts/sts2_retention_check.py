"""Controlled conflicting preferences on real visual proposals, no live actions."""
import copy,json,torch
from sts2_online_policy import Delta,distribution,update,remember,student,LAB,propose,F
from sts2_unified_cache import DATA,read,small
from PIL import Image
from sts2_online_env import OUT,write

@torch.no_grad()
def features():
    m=student(LAB/'rank.student.pt')
    imgs=[]
    for row in read('val')[:128]:
        with Image.open(DATA/row['image']) as im:imgs.append(torch.from_numpy(small(im)))
    chunks=[]
    for x in torch.stack(imgs).cuda().split(16):
        z=propose(m.net,x,None)
        p=z[2]+m.amount*m.judge(*z)
        f=torch.cat([F.layer_norm(z[3],(96,)),z[1]*2-1],-1)
        chunks.append((z[0],f,p))
    h,f,p=map(torch.cat,zip(*chunks))
    top,idx=p.topk(2,1)
    sel=(top[:,0]-top[:,1]).argsort()[:32]
    return h[sel],f[sel],p[sel],idx[sel]

def run():
    torch.set_num_threads(2)
    torch.manual_seed(123)
    h,f,p,idx=features()
    initial=Delta().cuda()
    old=distribution(initial,h,f,p).detach()
    bank=remember(initial,None,[(h,f,p,old,idx[:,0])])
    result={}
    for name,memory in [('baseline',None),('replay',bank),('adaptive',bank)]:
        net=copy.deepcopy(initial)
        accepted=0
        for _ in range(20):
            lp=distribution(net,h,f,p).detach()
            groups=[list(zip(*(t.split(1) for t in (h,f,p,lp,idx[:,j])))) for j in [0,1,0,1]]
            info=update(net,groups,[0,1,0,1],memory,backtrack=name=='adaptive')
            accepted+=int('skipped' not in info)
        with torch.no_grad():
            new=distribution(net,h,f,p)
            a,b,c,d=[t.cuda() for t in bank]
            result[name]=dict(accepted=accepted,old_kl=float((d.exp()*(d-distribution(net,a,b,c))).sum(1).mean()),
                new_choice_prob=float(new.exp().gather(1,idx[:,1:2]).mean()))
    write(OUT/'retention-check.json',result)
    print(result)

if __name__=='__main__':run()
