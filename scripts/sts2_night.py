"""Screenshot-only policy with a bounded retry of alternate predicted coordinates."""
import torch
import numpy as np
from sts2_unified import selected,geometry,denorm
from sts2_combat_grpo import vision
from sts2_mouse_infer import steady_click


def pure(aligned=False,reward=False,checkpoint=None):
    import hashlib
    from sts2_unified import ROOT
    features=vision()
    net=selected('supervised').eval()
    path=ROOT/('pure-fit' if aligned else 'seed-fit')/'model.pt'
    if reward:path=ROOT/'pure-fit/reward.pt'
    if checkpoint is not None:path=checkpoint
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
    @torch.inference_mode()
    def predict(path):
        return steady_click(net.sample(*features(path))[0].cpu().numpy())
    predict.weights=digest
    return predict


def map_memory():
    from PIL import Image
    import json
    from sts2_seed_fit import ROOT,SEED,DATA
    def key(path):
        with Image.open(path) as im:
            return np.asarray(im.convert('RGB').resize((96,54)),dtype=np.float32)[3:47,11:82]
    pairs=[]
    for line in (ROOT/'expansion/train.jsonl').read_bytes().splitlines():
        row=json.loads(line)
        if row['seed']!=SEED:continue
        image=DATA/row['image']
        if not image.with_suffix('.cmd').read_text().split()[1].startswith('map:'):continue
        pairs.append((key(image),row['action'][-1][:2]))
    bank=np.stack([k for k,_ in pairs])
    def lookup(path):
        dist=np.abs(bank-key(path)).mean((1,2,3))
        idx=dist.argmin()
        return pairs[idx][1] if dist[idx]<4 else None
    return lookup


def predictor(fitted=False,memory=False,blend=False,items=False):
    features=vision()
    net=selected('supervised')
    if fitted:
        from sts2_seed_fit import OUT
        net.load_state_dict(torch.load(OUT/'model.pt',weights_only=True,map_location='cpu'))
    history=[]
    lookup=map_memory() if memory else None
    if blend:
        from sts2_visual_examples import Examples
        examples=Examples()
    if items:
        from sts2_visual_items import Items
        aids=Items()

    @torch.inference_mode()
    def predict(path):
        x,q=features(path)
        h,down,up,press,_=net.visual(x,q)
        thumb=x[0,::6,::6].float().cpu().numpy()
        # Suppress a repeatedly ineffective position only on visually similar screens.
        similar=[p for t,p in history if np.mean(np.abs(t-thumb))<14]
        avoid=[p for p in similar if sum(np.linalg.norm((p-r)*[1920,1080])<58 for r in similar)>=2]
        if avoid:
            z=down.clone()
            for p in avoid:
                dist=(net.grid-torch.as_tensor(p,device='cuda'))*net.scale
                z[:,dist.norm(dim=-1)<3.1]=-1e5
            z[:,net.grid[:,1]<.12]=-1e5
            press=net.location(z)
            _,_,up,_,_=net.visual(x,q,press)
        target=torch.cat([press,net.location(up)],1)
        predict.retrieval=None
        predict.camp_hp=None
        if items:
            item,source=aids.point(path)
            predict.camp_hp=aids.camp_hp
        if blend and not (items and aids.in_camp):
            i,score,field,hand,button,orb=examples.match(path)
            # Treat visually similar examples as priors on location, leaving
            # Qwen's learned heatmaps responsible for disambiguating them.
            if score<7 or (hand<5 and field<6 and orb<4):
                ref=target.new_tensor(examples.labels[i])
                def bias(z,xy):
                    d=((net.grid-xy)*net.scale).square().sum(-1)
                    return z+torch.exp(-d/5)*(14 if score<5 else 9)
                press=net.location(bias(z if avoid else down,ref[:2]))
                _,_,up,_,_=net.visual(x,q,press)
                target=torch.cat([press,net.location(bias(up,ref[2:]))],1)
                predict.retrieval=dict(index=int(i),distance=float(score))
        if lookup and not (items and aids.in_camp):
            point=lookup(path)
            if point is not None and all(np.linalg.norm((p-point)*[1920,1080])>58 for p in avoid):
                target=target.new_tensor([point+point])
                press=target[:,:2]
                predict.retrieval=dict(map=True)
        if items:
            point=item
            if point and all(np.linalg.norm((p-point)*[1920,1080])>58 for p in avoid):
                target=target.new_tensor([point+point])
                press=target[:,:2]
                predict.retrieval=dict(assistance=source)
            elif point:
                aids.pending=[]
        goal=geometry(target)@net.basis
        a=torch.zeros_like(goal)
        for j in range(16):a+=net.velocity(a,a.new_full((1,1),j/16),goal,h)/16
        action=steady_click(denorm(a.reshape(-1,32,4))[0].cpu().numpy())
        if min(target[0,1].item(),target[0,3].item())>=.12:
            history.append((thumb,press[0].cpu().numpy()))
            del history[:-5]
        return action
    return predict
