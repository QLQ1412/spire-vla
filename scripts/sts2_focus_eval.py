"""Evaluate the composite on cached pixels and compare target heads."""
import argparse,json
import numpy as np
import torch
from sts2_ground_cache import BASE,DATA,atomic
from sts2_hand_attention import validation_data,selected
from sts2_enemy import selected as enemy_head
from sts2_mouse_infer import steady_click,decode
from sts2_spatial_eval import scores
from sts2_confirm_patch import match
from sts2_ui_cache import thumbnail
from sts2_ui_flow import load_ui
from sts2_ready import wait_needed

FOCUS=BASE/'focus'


def evaluate(name):
    FOCUS.mkdir(exist_ok=True)
    rows,x,mask,prev=validation_data(name)
    net=selected()
    enemy=enemy_head()
    metrics={}
    for mode in ['context','focus']:
        pred=prev.copy()
        pred[mask]=torch.cat([net.sample(part,enemy=enemy if mode=='focus' else None)
                             for part in x.split(48)]).cpu().numpy()
        pred=np.array([steady_click(a) for a in pred])
        if mode=='focus':
            from sts2_reward_support import alternative,bank
            ui,_=load_ui()
            for i,a in enumerate(pred):
                if np.linalg.norm((a[-1,:2]-bank()['first'])*[1920,1080])>35:continue
                rgb=thumbnail(DATA/rows[i]['image'])
                target=alternative(rgb,a[-1,:2])
                if target is not None:
                    _,out=ui.predict(torch.from_numpy(rgb)[None].cuda(),torch.from_numpy(target)[None])
                    pred[i]=steady_click(out[0].cpu().numpy())
        score=scores(rows,pred)
        metrics[mode]=score
        print(mode,{k:score[k]['both_64px'] for k in ('all','click','drag','drag/hand->enemy')},flush=True)
    # Templates are checked separately. The val/test splits have no active
    # confirm controls. Fail closed on a new match rather than reporting stale data.
    from sts2_confirm_patch import _cached,_load,_distance,_chroma
    bank,target,threshold,chroma=_load()
    ordered,patches=_cached(name)
    assert [r['image'] for r in ordered]==[r['image'] for r in rows]
    if ((_distance(patches,bank)<=threshold)&(_chroma(patches)>=chroma)).any():
        raise ValueError('An enabled confirmation requires full inference')
    waits=rejects=0
    for r,a in zip(rows,pred):
        decoded=decode(a,[0,0,1920,1080])
        if 'rejected' in decoded:rejects+=1
        elif wait_needed(DATA/r['image'],decoded):waits+=1
    print('would wait',waits,'rejected',rejects)
    atomic(FOCUS/f'pred-{name}.jsonl',''.join(json.dumps(dict(image=r['image'],action=a.tolist()),
        allow_nan=False)+'\n' for r,a in zip(rows,pred,strict=True)))
    atomic(FOCUS/f'eval-{name}.json',json.dumps(dict(metrics=metrics,waits=waits,rejected=rejects),indent=2))


if __name__=='__main__':
    torch.set_num_threads(2)
    p=argparse.ArgumentParser()
    p.add_argument('split',choices=['val','test'])
    evaluate(p.parse_args().split)
