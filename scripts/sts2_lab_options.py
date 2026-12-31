"""Offline-only transfer of the teacher's complete combat distribution to candidate gestures."""
import time,json,math,os
import torch
from torch import nn
import torch.nn.functional as F
from sts2_decision import Decision,decode,Verb
from sts2_execution import resolve
from sts2_unified_cache import DATA
from sts2_lab_rank import (LAB,setup,teacher,load_tiny,measure,save,read,data,write,build,Judge,
                           Policy,sha,K)

def options(name):
    rows=read(name)
    path=LAB/(name+'-combat.pt')
    if path.is_file():
        c=torch.load(path,map_location='cpu',weights_only=True)
        if c['manifest']==sha(LAB.parent/('act1-'+name+'.jsonl')):return c
    info=dict(manifest=sha(LAB.parent/('act1-'+name+'.jsonl')),n=0,unresolved=0)
    choices=torch.full((len(rows),48,5),-5000.)
    for i,r in enumerate(rows):
        p=DATA/r['image']
        cmd=' '.join(p.with_suffix('.cmd').read_text().split()[1:])
        if not cmd.startswith(('hand:','NEndTurnButton:')):continue
        if not p.with_suffix('.decision').exists():continue
        v=json.loads(p.with_suffix('.decision').read_bytes())
        dec=decode(v)
        lines=p.with_suffix('.state').read_text().splitlines()
        if dec.verb not in ('PLAY_CARD','END_TURN') or resolve(dec,lines)!=cmd:continue
        pts={u[0]:[int(u[1]),int(u[2])] for line in lines if len(u:=line.split())==3}
        actions=[]
        for a,pr in zip(dec.frame.actions,v['probabilities'],strict=True):
            if a[0] not in (Verb.PLAY_CARD,Verb.END_TURN):continue
            key=resolve(Decision(dec.frame,a,Verb(a[0]).name,dec.floor),lines)
            if key is None or any(x not in pts for x in key.split()):
                actions=[]
                break
            start,*end=key.split()
            actions.append([*pts[start],*pts[end[0] if end else start],pr])
        if not actions or len(actions)>48:
            info['unresolved']+=1
            continue
        choices[i,:len(actions)]=torch.tensor(actions)
        info['n']+=1
    print(name,info,flush=True)
    info['choices']=choices
    torch.save(info,path.with_suffix('.tmp'))
    os.replace(path.with_suffix('.tmp'),path)
    return info

def scores(xy,options):
    obj=options['choices'].to(xy.device)
    ref=obj[:,:,:4].view(len(obj),1,-1,2,2)
    diff=xy.view(len(obj),-1,1,2,2)*xy.new_tensor([1920,1080])-ref
    close=diff.norm(dim=-1).amax(-1)<=64
    supported=obj[:,0,4]>=0
    prob=obj[:,:,4].clamp_min(0)
    preference=(prob[:,None]*close.float()).amax(-1)/prob.amax(-1,keepdim=True).clamp_min(1e-6)
    return supported,close.any(-1),preference

def assess(xy,opt):
    s,ok,p=scores(xy,opt)
    return dict(n=int(s.sum()),covered=int(ok[s,0].sum()),relative_pref=round(float(p[s,0].mean()),4))

def run():
    setup()
    train=options('train')
    val=options('val')
    base=load_tiny(teacher(),'kd-42')
    tr,mask=build(base,'train')
    va,vmask=build(base,'val')
    s,ok,p=scores(tr[1],train)
    sv,okv,pv=scores(va[1],val)
    def stat(ix):
        n=torch.arange(len(ix),device=ix.device)
        return dict(matched=int(vmask[n,ix].sum()),covered=int(okv[n,ix].sum()),n=int(sv.sum()),
                    relative_pref=round(float(pv[n,ix][sv].mean()),4),swaps=int((ix!=0).sum()))
    report=dict(baseline=stat(va[2].argmax(-1)),oracle=int(okv.any(-1).sum()),history=[])
    print('control',report,flush=True)
    best=None
    for mode in ['joint','feasible']:
        torch.manual_seed(579)
        model=Judge().cuda()
        optimizer=torch.optim.AdamW(model.parameters(),lr=.0007,weight_decay=.015)
        hard=mask.float()/mask.sum(1,keepdim=True).clamp_min(1)
        soft=p.pow(1.5)
        soft=soft/soft.sum(1,keepdim=True).clamp_min(1e-6)
        y=torch.where((s & ok.any(1))[:,None],.5*hard+.5*soft,hard)
        for ep in range(9):
            optimizer.param_groups[0]['lr']=.0007*(.15+.85*math.cos(math.pi*ep/18)**2)
            model.train()
            for ix in torch.randperm(len(mask),device='cuda').split(128):
                logits=model(*(a[ix] for a in tr[:-1]))
                loss=F.cross_entropy(logits,y[ix])
                if mode=='feasible':
                    bce=F.binary_cross_entropy_with_logits(logits,ok[ix].float(),reduction='none')
                    loss=loss+1.4*(bce*s[ix,None]).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
            model.eval()
            with torch.no_grad():
                out=model(*va[:-1])
                for w in [.1,.25,.5,1.,2.]:
                    stats=stat((va[2]+w*out).argmax(1))
                    item=dict(mode=mode,epoch=ep+1,weight=w,**stats)
                    report['history'].append(item)
                    if stats['matched']<report['baseline']['matched']-2:continue
                    rank=(stats['covered'],stats['matched'],stats['relative_pref'],-stats['swaps'])
                    if best is None or rank>best:
                        best=rank
                        save(LAB/'options.pt',model)
                        report['selected']=item
            print(mode,ep+1,report.get('selected'),flush=True)
    if best is not None:
        model.load_state_dict(torch.load(LAB/'options.pt',map_location='cpu',weights_only=True))
        policy=Policy(base,model,report['selected']['weight'])
        v=data('val')
        report['val']=measure(policy,v)[0]
        print(report['val'],flush=True)
    write(LAB/'options.json',report)

if __name__=='__main__':run()
