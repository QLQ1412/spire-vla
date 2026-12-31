"""Predict one mouse gesture from the game viewport. Never inject OS events."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image
from sts2_act1_split import pixels
from sts2_flow_eval import events,load_predictor


def steady_click(raw):
    """Constrain a click to one stationary hold. Leave drags and rejected paths alone."""
    x=np.asarray(raw,dtype=float)
    if x.shape!=(32,4) or not np.isfinite(x).all():
        return x
    edges=events(x[:,2]>=.5)
    if not edges or edges[1]!=31 or (x[:,:2]<0).any() or (x[:,:2]>1).any():
        return x
    down,up=edges
    segment=x[down:up+1,:2]
    if np.linalg.norm((segment-segment[0])*[1920,1080],axis=1).max()>80:
        return x
    anchor=np.median(segment,axis=0)
    out=x.copy()
    out[down-1:,:2]=anchor
    return out


def decode(raw,viewport):
    left,top,w,h = viewport
    x = np.asarray(raw,dtype=float)
    if x.shape!=(32,4) or not np.isfinite(x).all() or min(w,h)<=0:
        raise ValueError('Expected finite 32x4 mouse path and a positive viewport')
    result = dict(viewport=list(viewport),action=x.tolist(),events=[])
    button = x[:,2]>=.5
    edges = events(button)
    if edges is None or edges[1]!=31:
        return dict(result,rejected='invalid button sequence')
    if (x[:,:2]<0).any() or (x[:,:2]>1).any():
        return dict(result,rejected='outside viewport')
    if not (.25<=x[1:,3].sum()<=4.) or x[1:,3].min()<=0 or x[1:,3].max()>.25:
        return dict(result,rejected='invalid timing')
    elapsed = 0.
    for i,(u,v,_,dt) in enumerate(x):
        elapsed += dt if i else 0.
        px,py = pixels(u,v,w,h,left,top)
        kind = 'down' if i==edges[0] else 'up' if i==edges[1] else 'move'
        result['events'].append(dict(t_ms=round(1000*elapsed,2),x=px,y=py,left=int(button[i]),kind=kind))
    return result


def predictor(name,seed):
    if name in ('shared','context','supervised','auxiliary'):
        from sts2_unified import predictor as unified_predictor
        return unified_predictor(name)
    if name=='stable':
        base=predictor('ui',seed)
        return lambda path:steady_click(base(path))
    if name=='qwen':
        return load_predictor(SimpleNamespace(latest=False,device='cuda',fixed_noise=True,
                                              seed=seed,steps=10),{})
    import torch
    use_draw=name=='draw'
    rescue=use_draw or name=='rescue'
    trail=rescue or name=='trail'
    camp=trail or name=='camp'
    confirm=camp or name=='focus'
    if rescue:
        from sts2_topdeck import match as topdeck
    if trail:
        from sts2_map import selected as map_head
        reachable=map_head()
    if confirm:
        if camp:
            from sts2_camp import match as heal
        from sts2_confirm_patch import match
        from sts2_reward_support import alternative
        from sts2_enemy import selected as enemy_head
        enemy=enemy_head()
        name='ui'
    from sts2_spatial_cache import WORK,encoder,read_rgb
    from sts2_spatial_flow import load_head
    selection = json.loads((WORK/'selection.json').read_bytes())
    if selection['sha256']!=hashlib.sha256((WORK/'head.pt').read_bytes()).hexdigest():
        raise ValueError('Validation settings do not match this head')
    scale,temperature = selection['params']
    embed = encoder('cuda')
    head = load_head()
    if name=='ui':
        from sts2_ui_flow import load_ui
        from sts2_ui_eval import route
        from sts2_ui_cache import thumbnail
        ui,ui_names=load_ui()
    if name in ('grounded','ui'):
        from sts2_ground_eval import selected,drags
        if confirm:
            from sts2_hand_attention import selected
        from sts2_ground_cache import crop
        if use_draw:
            from sts2_draw_train import selected as draw_policy
            drag_head=draw_policy(hard=True)
        else:
            drag_head=selected()
    if name in ('prior','grounded','ui'):
        from sts2_spatial_prior import Prior,BANK
        choice = json.loads((WORK/'prior-selection.json').read_bytes())
        if choice['checkpoint']!=selection['sha256'] or choice['bank']!=hashlib.sha256(BANK.read_bytes()).hexdigest():
            raise ValueError('Unvalidated visual prior')
        prior = Prior()
        scale,temperature = 0.,.1
    noise = torch.randn(1,128,generator=torch.Generator().manual_seed(seed)).cuda()*scale

    def predict(path):
        with Image.open(path) as image:
            image.load()
            raw=compute(image)
            return steady_click(raw) if confirm else raw

    def compute(path):
        if name=='ui':
            rgb=thumbnail(path)
            inputs=torch.from_numpy(rgb).cuda()[None]
            if confirm:
                target=match(rgb)
                if target is None and rescue:
                    target=topdeck(rgb)
                if target is not None:
                    _,path_out=ui.predict(inputs,torch.from_numpy(target)[None])
                    return path_out[0].cpu().numpy()
            accept,click=route(ui,inputs,reachable if trail else None,ui_names)
            if accept[0]:
                if confirm:
                    xy=click[0,-1,:2]
                    target=heal(rgb,path,xy) if camp else None
                    if target is None:target=alternative(rgb,xy)
                    if target is not None:
                        _,path_out=ui.predict(inputs,torch.from_numpy(target)[None])
                        return path_out[0].cpu().numpy()
                return click[0]
        features = embed([read_rgb(path)])
        bias = prior.image(path,choice['mode']) if name in ('prior','grounded','ui') else None
        base=head.sample(features,noise,temperature=temperature,prior_bias=bias).cpu().numpy()
        if name in ('grounded','ui') and drags(base)[0]:
            return drag_head.sample(torch.from_numpy(crop(path)).cuda()[None],enemy=enemy if confirm else None)[0].cpu().numpy()
        if confirm:
            xy=base[0,-1,:2]
            target=heal(rgb,path,xy) if camp else None
            if target is None:target=alternative(rgb,xy)
            if target is not None:
                _,path_out=ui.predict(inputs,torch.from_numpy(target)[None])
                return path_out[0].cpu().numpy()
        return base[0]
    return predict


def self_test():
    a = np.repeat([[.5,.5,0,.04]],32,axis=0)
    a[17:-1,2] = 1
    a[31,0:2] = 1
    assert np.array_equal(steady_click(a),a)
    click=a.copy()
    click[31,:2]=[.52,.51]
    assert not np.ptp(steady_click(click)[17:,:2],axis=0).any()
    assert np.array_equal(steady_click(click)[:,2:],click[:,2:])
    for w,h in ((1280,720),(1920,1080),(2560,1440)):
        rect = (-20,28,w,h)
        r = decode(a,rect)['events']
        assert r[17]['kind']=='down' and r[-1]['kind']=='up'
        assert r[-1]['x']==w-21 and r[-1]['y']==h+27 and r[0]['t_ms']==0
        assert r[17]['x']==w//2-20 and r[17]['y']==h//2+28
        for i,j,v in [(1,0,-.01),(2,3,-.01),(25,2,0),(31,2,1)]:
            bad = a.copy()
            bad[i,j] = v
            assert not decode(bad,rect)['events']
    print('Mouse conversion and rejection checks passed')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('image',nargs='?',type=Path)
    p.add_argument('--model',choices=['qwen','spatial','prior','grounded','ui','stable','focus','camp','trail','rescue','draw','shared','context','supervised','auxiliary'],default='qwen')
    p.add_argument('--viewport',type=int,nargs=4,metavar=('LEFT','TOP','WIDTH','HEIGHT'))
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--repeat',type=int,default=1)
    p.add_argument('--output',type=Path)
    p.add_argument('--self-test',action='store_true')
    args = p.parse_args()
    if args.self_test:
        return self_test()
    if not args.image or args.repeat<1:
        p.error('Supply a screenshot and a positive repeat count')
    with Image.open(args.image) as im:
        viewport = args.viewport or [0,0,*im.size]
    if args.output and (args.output.suffix.lower()!='.json' or args.output.exists()):
        p.error('Use a new .json output path')
    predict = predictor(args.model,args.seed)
    times = []
    for _ in range(args.repeat):
        start = time.perf_counter()
        raw = predict(args.image)
        result = decode(raw,viewport)
        times.append(round((time.perf_counter()-start)*1000,2))
    result.update(model=args.model,seed=args.seed,latency_ms=times)
    payload = json.dumps(result,indent=2,allow_nan=False)
    if args.output:
        with args.output.open('x',encoding='utf8') as out:
            out.write(payload)
        print('events',len(result['events']),result.get('rejected','OK'),'latency_ms',times)
    else:
        print(payload)


if __name__=='__main__':
    main()
