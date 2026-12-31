"""Test whether visual retrieval improves the prior of the learned flow field.

Only training thumbnails and their coarse motion groups enter the bank.
At inference the RGB image provides a bias to the spatial head, never a
pre-recorded mouse path. All 32 points are integrated by the flow model.
"""
import argparse
import hashlib
import json
import numpy as np
from PIL import Image
import torch
from sts2_flow_eval import OUT,atomic,split
from sts2_visual_baseline import thumbnails
from sts2_spatial_cache import WORK,rows_for
from sts2_spatial_eval import scores
from sts2_spatial_flow import blocks,group_targets,K,load_head

SETTINGS = {'one':(1,1.),'local':(7,1.),'hand':(7,3.)}
BANK = WORK/'thumbnail-prior.npz'


def build():
    rows = rows_for('train')
    manifest = json.loads((OUT/'manifest.json').read_bytes())
    train = split('train')
    lookup = {r['image']:i for i,r in enumerate(train)}
    rgb = thumbnails(train,'train',manifest['train'])[[lookup[r['image']] for r in rows]]
    centers,group = group_targets(torch.tensor([r['action'] for r in rows]))
    torch.testing.assert_close(centers,load_head('cpu').means)
    with BANK.with_suffix('.tmp').open('wb') as f:
        np.savez(f,rgb=rgb,group=group.numpy())
    BANK.with_suffix('.tmp').replace(BANK)


class Prior:
    def __init__(self,device='cuda'):
        with np.load(BANK,allow_pickle=False) as f:
            self.bank = torch.from_numpy(f['rgb']).to(device).float()
            self.group = torch.from_numpy(f['group']).to(device)
        self.device = device
        self.weight = torch.zeros(36,64,3,device=device)
        self.weight[26:,11:53,:] = 1
        self.weight = self.weight.flatten()
        self.norm = self.bank.square().sum(1)
        self.lower = self.bank.square()@self.weight

    def bias(self,rgb,mode):
        k,mult = SETTINGS[mode]
        x = torch.as_tensor(rgb,device=self.device,dtype=torch.float32).reshape(-1,6912)
        w = 1+(mult-1)*self.weight
        d = (self.norm+(mult-1)*self.lower)[None,:]+(x.square()@w)[:,None]-2*((x*w)@self.bank.T)
        d,idx = d.clamp_min(1.).topk(k,largest=False)
        mass = d.new_zeros(len(x),K)
        mass.scatter_add_(1,self.group[idx],(-3*(d/d[:,:1]-1)).softmax(1))
        return torch.log1p(100*mass)

    def image(self,path,mode):
        if isinstance(path,Image.Image):
            thumb = path.reduce(30).convert('RGB') if path.size==(1920,1080) else path.convert('RGB').resize((64,36),Image.Resampling.BOX)
            return self.bias(np.array(thumb),mode)
        with Image.open(path) as im:
            thumb = im.reduce(30).convert('RGB') if im.size==(1920,1080) else im.convert('RGB').resize((64,36),Image.Resampling.BOX)
        return self.bias(np.array(thumb),mode)


def evaluate(name):
    if name=='val':
        build()
    chosen = WORK/'prior-selection.json'
    checkpoint = hashlib.sha256((WORK/'head.pt').read_bytes()).hexdigest()
    identity = hashlib.sha256(BANK.read_bytes()).hexdigest()
    modes = list(SETTINGS)
    if name=='test':
        selection = json.loads(chosen.read_bytes())
        if checkpoint!=selection['checkpoint'] or identity!=selection['bank']:
            raise ValueError('Model or bank mismatch')
        modes = [selection['mode']]
    rows = rows_for(name)
    digest = (json.loads((OUT/'manifest.json').read_bytes())['val'] if name=='val'
              else json.loads((OUT/'holdout-report.json').read_bytes())['sha256'])
    queries = thumbnails(rows,name,digest)
    prior = Prior()
    head = load_head()
    results = {mode:[] for mode in modes}
    for offset,features,batch in blocks(name,rows):
        noise = torch.zeros(len(batch),128,device='cuda')
        for mode in modes:
            bias = prior.bias(queries[offset:offset+len(batch)],mode)
            path = head.sample(features,noise,temperature=.1,prior_bias=bias)
            results[mode].extend(path.cpu().tolist())
    report = {}
    for mode in modes:
        report[mode] = scores(rows,results[mode])
        print(mode,{k:report[mode]['all'][k] for k in ('valid','both_32px','both_64px')})
    best = max(modes,key=lambda m:(report[m]['all']['both_32px'],report[m]['all']['both_64px']))
    if name=='val':
        atomic(chosen,json.dumps(dict(mode=best,bank=identity,checkpoint=checkpoint)))
    report['selected'] = best
    atomic(WORK/f'prior-eval-{name}.json',json.dumps(report,indent=2,allow_nan=False))
    atomic(WORK/f'prior-pred-{name}.jsonl',''.join(json.dumps(dict(image=r['image'],action=a),
               allow_nan=False)+'\n' for r,a in zip(rows,results[best],strict=True)))


if __name__=='__main__':
    torch.set_num_threads(2)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('split',choices=['val','test'])
    evaluate(p.parse_args().split)
