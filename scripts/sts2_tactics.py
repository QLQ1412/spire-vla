"""Finetune slot ranking with visual supervision for damage, block, energy and playability."""
import hashlib,json,os,time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sts2_ground_cache import rows_for,key,BASE,atomic
from sts2_grounded import conv
from sts2_hand_attention import Attentive,data,selected as init,validation_data
from sts2_enemy import selected as enemy_head
from sts2_tactics_cache import WORK,load
from sts2_mouse_infer import steady_click,decode
from sts2_spatial_eval import scores


class Tactical(Attentive):
    def __init__(self):
        super().__init__()
        self.player=nn.Sequential(conv([3,12,24,32]),nn.AdaptiveAvgPool2d((5,8)),nn.Flatten(),
                                  nn.Linear(1280,80),nn.LayerNorm(80),nn.SiLU())
        self.intent=nn.Sequential(conv([3,12,24,32]),nn.AdaptiveAvgPool2d((8,12)),nn.Flatten(),
                                  nn.Linear(3072,80),nn.LayerNorm(80),nn.SiLU())
        self.auxiliary=nn.Linear(160,20)
        self.interaction=nn.Sequential(nn.Linear(160+128+2,128),nn.SiLU(),nn.Linear(128,2))

    def visual(self,x,count=None,extra=False):
        base=x[:,:207360]
        h,n,p,k,c,e,pos=super().visual(base,count)
        hud=x[:,207360:].reshape(-1,108,192,3).permute(0,3,1,2).float()/127.5-1
        board=base[:,92160:].reshape(-1,160,240,3).permute(0,3,1,2).float()/127.5-1
        context=torch.cat([self.player(hud),self.intent(board)],1)
        aux=self.auxiliary(context).reshape(-1,4,5)
        delta=self.interaction(torch.cat([context[:,None].expand(-1,10,-1),c.softmax(-1),k.softmax(-1)],-1))
        result=(h,n,p+delta[:,:,0],k,c,e,pos)
        return (*result,aux,delta[:,:,1]) if extra else result

    def loss(self,x,d):
        h,n,p,k,c,e,pos,aux,legal=self.visual(x,d['counts'],extra=True)
        extra=d['tactics']
        classification=F.cross_entropy(aux.flatten(0,1),extra[:,:4].flatten())
        mask=extra[:,4:]>=0
        playable=F.binary_cross_entropy_with_logits(legal[mask],extra[:,4:][mask].float())
        return (F.cross_entropy(p,d['distribution'])+.65*classification+.35*playable
                +.5*F.cross_entropy(n,d['counts'])+.35*F.cross_entropy(k.flatten(0,1),d['kind'].flatten())
                +.25*F.cross_entropy(c.flatten(0,1),d['card'].flatten()))

    def sample(self,x,steps=16,enemy=None):
        class EnemyView:
            def predict(self,z):return enemy.predict(z[:,:207360])
        return super().sample(x,steps,EnemyView() if enemy is not None else None)


def validation(name):
    rows,x,mask,_=validation_data(name)
    hud,_=load(name,[r for r,take in zip(rows,mask) if take])
    existing=list(map(json.loads,(BASE/'focus'/f'pred-{name}.jsonl').read_bytes().splitlines()))
    if [r['image'] for r in rows]!=[r['image'] for r in existing]:raise ValueError('Order mismatch')
    return rows,torch.cat((x,hud),1),mask,np.array([r['action'] for r in existing])


def evaluate(model,enemy,inputs):
    rows,x,mask,prev=inputs
    model.eval()
    pred=prev.copy()
    pred[mask]=torch.cat([model.sample(a,enemy=enemy) for a in x.split(48)]).cpu().numpy()
    pred=np.stack([steady_click(a) for a in pred])
    rejected=sum('rejected' in decode(a,[0,0,1920,1080]) for a in pred)
    m=scores(rows,pred)
    return dict(metrics=m,score=m['drag']['both_32px']+m['drag']['both_64px']-rejected,rejected=rejected),pred


def train(epochs=10):
    torch.manual_seed(106)
    x,d=data()
    rows=rows_for('train')+rows_for('finish')
    rows=[rows[i] for i in d['ids'].tolist()]
    hud,labels=load('train',rows)
    x=torch.cat((x,hud),1)
    del hud
    model=Tactical().cuda()
    initial=init()
    original=set(dict(initial.named_parameters()))
    missed=model.load_state_dict(initial.state_dict(),strict=False)
    assert not missed.unexpected_keys and all(k.startswith(('player.','intent.','interaction.','auxiliary.')) for k in missed.missing_keys)
    del initial
    groups=[dict(params=[v for k,v in model.named_parameters() if (k in original)==old],lr=rate)
            for old,rate in [(True,.00008),(False,.001)]]
    opt=torch.optim.AdamW(groups,weight_decay=.01)
    val=validation('val')
    enemy=enemy_head()
    values={k:d[k].cuda() for k in ('counts','selected','kind','card')}
    soft=torch.load(BASE/'distill/soft.pt',map_location='cpu',weights_only=True)
    assert soft['version']==key(rows)
    values['distribution']=.5*soft['d'].cuda()+.5*F.one_hot(values['selected'],10)
    values['tactics']=labels
    history={}
    for ep in range(1,epochs+1):
        ck=WORK/f'epoch-{ep}.pt'
        if ck.exists():
            st=torch.load(ck,map_location='cpu',weights_only=True)
            model.load_state_dict(st['model'])
            opt.load_state_dict(st['optimizer'])
            torch.cuda.set_rng_state(st['rng'])
            history[ep]=st['stats']
            continue
        start=time.monotonic()
        model.train()
        losses=[]
        if ep==7:
            for g in opt.param_groups:g['lr']*=.3
        for idx in torch.randperm(len(x),device='cuda').split(48):
            opt.zero_grad(set_to_none=True)
            loss=model.loss(x[idx],{k:v[idx] for k,v in values.items()})
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        stats,_=evaluate(model,enemy,val)
        stats['loss']=float(np.mean(losses))
        history[ep]=stats
        print(ep,round(time.monotonic()-start,1),stats['loss'],stats['metrics']['drag']['both_64px'],flush=True)
        torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.cuda.get_rng_state(),
                        stats=stats),WORK/'epoch.tmp')
        os.replace(WORK/'epoch.tmp',ck)
        atomic(WORK/'progress.json',json.dumps(history,indent=2))
    best=max(history,key=lambda i:history[i]['score'])
    digest=hashlib.sha256((WORK/f'epoch-{best}.pt').read_bytes()).hexdigest()
    atomic(WORK/'selection.json',json.dumps(dict(epoch=best,sha256=digest)))
    print('selected',best)


def selected():
    cfg=json.loads((WORK/'selection.json').read_bytes())
    ck=WORK/f"epoch-{cfg['epoch']}.pt"
    if hashlib.sha256(ck.read_bytes()).hexdigest()!=cfg['sha256']:raise ValueError('checkpoint mismatch')
    m=Tactical()
    m.load_state_dict(torch.load(ck,weights_only=True,map_location='cpu')['model'])
    return m.cuda().eval()


if __name__=='__main__':
    torch.set_num_threads(2)
    train()
    for name in ['val','test']:
        inputs=validation(name)
        result,pred=evaluate(selected(),enemy_head(),inputs)
        print(name,result['metrics']['all']['both_64px'],result['metrics']['drag']['both_64px'])
        atomic(WORK/f'eval-{name}.json',json.dumps(result,indent=2))
        atomic(WORK/f'pred-{name}.jsonl',''.join(json.dumps(dict(image=r['image'],action=a.tolist()),
               allow_nan=False)+'\n' for r,a in zip(inputs[0],pred,strict=True)))
