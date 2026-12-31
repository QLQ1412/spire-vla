"""Apply the winning replay mix with teacher ranking and limited full-inventory replay."""
import copy,json,time,math
import torch
from sts2_final_fit import (OUT,ROOT,checked,cached,SEEDS,join,take,schedule,rare,configure,
    selected,data,measure,blend,atomic,save,sha,STEPS)
from sts2_unified_labels import targets
from sts2_unified_cache import prepare,project,projection,encoder,DATA
from sts2_pure_fit import read_state
import numpy as np

def challenge():
    # Separate diagnostic only, not a training or selection input.
    d=DATA/'flow-pilot/batch-639334500162238477/AAEE3592132'
    # The online guard stores one labeled triple. This diagnostic uses six frames.
    cache=OUT/'inventory-six-frames.pt'
    if not cache.exists():
        imgs=[]
        for p in sorted(d.glob('*.ack'))[-6:]:
            st,pts=read_state(p)
            if sum(k.startswith('NPotion:') and v[1]<80 for k,v in pts.items())!=3 or 'reward:PotionReward' not in pts: continue
            imgs.append(prepare((p.with_suffix('.png'),True)))
        if len(imgs)!=6:raise ValueError('Missing inventory case')
        enc=encoder('cuda')
        x=torch.from_numpy(np.stack([a for a,b in imgs]))
        q=project(enc([b for a,b in imgs]),projection()).half().cpu()
        torch.save((x,q),cache)
    return torch.load(cache,weights_only=True,map_location='cuda')

def refine():
    checked()
    torch.set_num_threads(3)
    start=json.loads((OUT/'selection.json').read_bytes())
    if sha(OUT/'selected.pt')!=start['sha256']:raise ValueError('Selection changed')
    x=data('train')
    v=data('val')
    ext=join(*(cached(seed) for seed in SEEDS))
    full=torch.tensor(rare()['full'],device='cuda')
    lab=targets()
    core=selected('supervised')
    reports=[]
    best=None
    def evaluate(net,name,i):
        nonlocal best
        val=measure(net,v)[0]
        pot=measure(net,take(x,full))[0]
        extra=measure(net,ext)[0]
        stats=dict(mode=name,step=i,val=val,full_train=pot,extra_train=extra)
        reports.append(stats)
        print(name,i,'val',val['hit'],'drag',val['drag_hit'],'invalid',val['rejected'],'inventory_train',pot['hit'],'extra_train',extra['hit'],flush=True)
        if val['rejected'] or val['click_hit']<208 or pot['rejected'] or extra['rejected']:return
        rank=(val['hit'],val['drag_hit'],pot['hit'])
        if best is None or rank>best[0]:
            best=rank,stats
            save(OUT/'winner.pt',net)
    prev=copy.deepcopy(core)
    prev.load_state_dict(torch.load(OUT/'selected.pt',map_location='cpu',weights_only=True))
    evaluate(prev,start['selected']['mode'],start['selected']['step'])
    for mode in ('balanced','ranked','ranked-all'):
        torch.manual_seed(42)
        net=copy.deepcopy(core)
        avg=copy.deepcopy(net).requires_grad_(False)
        params,opt=configure(net,.000065)
        if mode=='ranked-all':
            for mod in (net.rgb,net.mid,net.qwen):
                mod.requires_grad_(True)
                opt.add_param_group(dict(params=list(mod.parameters()),lr=.00001))
                params.extend(mod.parameters())
        a=schedule(len(x[0]),STEPS*32).view(STEPS,32)
        b=schedule(len(ext[0]),STEPS*16).view(STEPS,16)
        c=full[schedule(len(full),STEPS)]
        for i in range(STEPS):
            idx=torch.cat((a[i],c[i:i+1]))
            batch=join(take(x,idx),take(ext,b[i,:15]))
            labels=None
            if mode!='balanced':
                labels=[torch.cat((t[idx],t.new_full((15,*t.shape[1:]),-1 if j==1 else 0))) for j,t in enumerate(lab)]
            lr=.000065*(.2+.8*math.cos(math.pi*i/(2*STEPS))**2)
            for j,g in enumerate(opt.param_groups):g['lr']=lr if j==0 else lr*.15
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss,flow=net.loss(*batch,labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            blend(avg,net,.05)
            if not (i+1)%92:evaluate(avg,mode,i+1)
    if not best:raise ValueError('No eligible checkpoint')
    log=dict(selected=best[1],history=reports,sha256=sha(OUT/'winner.pt'),audit=sha(OUT/'audit.json'))
    atomic(OUT/'winner.json',json.dumps(log,indent=2))
    print('locked',best[1]['mode'],best[1]['step'],flush=True)

if __name__=='__main__':refine()
