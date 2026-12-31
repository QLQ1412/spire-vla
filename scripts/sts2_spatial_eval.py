"""Choose a flow integration setting on validation only, then freeze it for test."""
import argparse
from collections import defaultdict
import hashlib
import json
import time
import torch
from sts2_flow_eval import measure, summarize, DATA, atomic
from sts2_spatial_cache import WORK,rows_for,version
from sts2_spatial_flow import blocks, load_head

MODES = {'draw':(1.,1.),'cool':(.3,.3),'centre':(0.,.1)}


def scores(rows,predictions):
    groups = defaultdict(list)
    for r,p in zip(rows,predictions,strict=True):
        path = DATA/r['image']
        controls = path.with_suffix('.cmd').read_text(encoding='utf8').split()[1:]
        kind = 'drag' if len(controls)==2 else 'click'
        size = list(map(int,path.with_suffix('.meta').read_text().split()[1:3]))
        metrics = measure(r['action'],p,size)
        for key in ['all',kind,kind+'/'+'->'.join(c.split(':')[0] for c in controls)]:
            groups[key].append(metrics)
    return {key:summarize(vals) for key,vals in groups.items()}


@torch.inference_mode()
def run(name):
    model = load_head()
    rows = rows_for(name)
    identity = hashlib.sha256((WORK/'head.pt').read_bytes()).hexdigest()
    selection = WORK/'selection.json'
    modes = list(MODES)
    if name=='test':
        choice = json.loads(selection.read_bytes())
        if choice['sha256']!=identity or choice['params']!=list(MODES[choice['mode']]):
            raise ValueError('Model or decoding parameters changed since validation')
        modes = [choice['mode']]
    start = time.monotonic()
    gen = torch.Generator().manual_seed(42)
    predictions = {k:[] for k in modes}
    for offset,features,batch in blocks(name,rows):
        noise = torch.randn((len(batch),128),generator=gen).cuda()
        for k in modes:
            scale,temp = MODES[k]
            actions = model.sample(features,noise*scale,temperature=temp)
            predictions[k].extend(actions.cpu().tolist())
    report = dict(split=name,sha256=identity,features=version(rows),seconds=time.monotonic()-start)
    for mode,actions in predictions.items():
        report[mode] = scores(rows,actions)
        print(mode,{key:report[mode]['all'][key] for key in ('valid','both_32px','both_64px','path_px')})
    best = max(modes,key=lambda k:(report[k]['all']['both_32px'],report[k]['all']['both_64px']))
    report['selected'] = best
    if name=='val':
        atomic(selection,json.dumps(dict(mode=best,params=MODES[best],sha256=identity)))
    atomic(WORK/f'eval-{name}.json',json.dumps(report,indent=2,allow_nan=False))
    atomic(WORK/f'pred-{name}.jsonl',''.join(json.dumps(dict(image=r['image'],action=a),allow_nan=False)+'\n'
                                           for r,a in zip(rows,predictions[best],strict=True)))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('split',choices=['val','test'])
    run(p.parse_args().split)
