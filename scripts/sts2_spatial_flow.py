"""A separate, one-pass spatial flow experiment. No game metadata as input.

Trajectory means are fitted to training mouse coordinates only. The conditional
velocity field combines a Gaussian mixture drift with a learned correction.
The auxiliary distribution over trajectory groups supervises the image encoder
projection. Inference integrates all 128 coordinates, without a control lookup.
"""
import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sts2_spatial_cache import WORK, rows_for, version, cache_dir, CHUNK, atomic

K = 96
BATCH = 8
SHIFT = [.55,.63,.5,.05]
SCALE = [5.,5.,2.,50.]


def norm(y):
    return (y-y.new_tensor(SHIFT))*y.new_tensor(SCALE)


def denorm(x):
    return x/x.new_tensor(SCALE)+x.new_tensor(SHIFT)


def group_targets(y):
    # Farthest-first on observed press and release pixels, without command labels.
    i = torch.arange(len(y))
    down = y[i,y[:,:,2].argmax(1),:2]
    points = torch.cat([down,y[:,-1,:2]],1)*y.new_tensor([1920,1080]*2)
    dist = torch.full((len(y),),torch.inf)
    centers = []
    for _ in range(K):
        center = points[dist.argmax()]
        centers.append(center)
        dist = torch.minimum(dist,(points-center).square().sum(-1))
    membership = torch.cdist(points,torch.stack(centers)).argmin(1)
    w = F.one_hot(membership,K).T.float()
    if not w.sum(1).min():
        raise ValueError('Insufficient distinct mouse gestures')
    w = w/w.sum(1,keepdim=True)
    clean = norm(y).flatten(1)
    return w@clean,membership


class SpatialFlow(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('means',torch.zeros(K,128))
        self.project = nn.Sequential(nn.LayerNorm(2048),nn.Linear(2048,64),nn.GELU())
        self.grid = nn.Sequential(nn.Conv2d(64,48,3,padding=1),nn.GroupNorm(6,48),nn.GELU(),
                                  nn.Conv2d(48,24,3,padding=1),nn.GroupNorm(4,24),nn.GELU(),
                                  nn.Flatten(),nn.Linear(24*10*18,256),nn.LayerNorm(256),nn.GELU())
        self.prior = nn.Linear(256,K)
        self.correct = nn.Sequential(nn.Linear(128*2+256+16,384),nn.SiLU(),
                                     nn.Linear(384,384),nn.SiLU(),nn.Linear(384,128))
        nn.init.zeros_(self.correct[-1].weight)
        nn.init.zeros_(self.correct[-1].bias)

    def condition(self,features):
        h = self.grid(self.project(features.float()).permute(0,3,1,2))
        return h,self.prior(h)

    def velocity(self,x,t,h,logits):
        # Isotropic residual scale of 0.15 around each reference trajectory.
        # Temper the likelihood because neighbouring samples are correlated.
        var = (1-t).square()+.15**2*t.square()
        similarity = (x@self.means.T - .5*t*self.means.square().sum(1))*t/var
        mean = (logits+similarity*.3).softmax(1)@self.means
        drift = mean+((.15**2*t-(1-t))/var)*(x-t*mean)
        phase = t*torch.arange(1,9,device=x.device)*torch.pi
        extra = self.correct(torch.cat([x,mean,h,phase.cos(),phase.sin()],1))
        return drift+extra

    def objective(self,features,y,group):
        h,logits = self.condition(features)
        clean = norm(y).flatten(1)
        # Four independent noise times share one screenshot feature extraction.
        clean,h,logits4 = [a.repeat(4,1) for a in (clean,h,logits)]
        noise = torch.randn_like(clean)
        t = (torch.arange(4,device=y.device).repeat_interleave(len(y))[:,None]
             +torch.rand(len(clean),1,device=y.device))/4
        pred = self.velocity(noise.lerp(clean,t),t,h,logits4)
        loss = F.mse_loss(pred,clean-noise)
        auxiliary = F.cross_entropy(logits,group)
        return loss,auxiliary

    @torch.inference_mode()
    def sample(self,features,noise,steps=16,temperature=1.,prior_bias=None):
        h,logits = self.condition(features)
        if prior_bias is not None:
            logits = logits+prior_bias
        x = noise.reshape(len(features),128)
        for i in range(steps):
            t = x.new_full((len(x),1),i/steps)
            x = x+self.velocity(x,t,h,logits/temperature)/steps
        return denorm(x.reshape(-1,32,4))


def blocks(name,rows,start=0):
    folder = cache_dir(name,rows)
    if json.loads((folder/'complete.json').read_bytes())['version']!=version(rows):
        raise ValueError('Cache version changed')
    for offset in range(start,len(rows),CHUNK):
        part = torch.load(folder/f'{offset:06}.pt',map_location='cpu',weights_only=True)
        batch = rows[offset:offset+CHUNK]
        if part['images'] != [r['image'] for r in batch]:
            raise ValueError('Features out of order')
        yield offset,part['features'].cuda(),batch


def train():
    torch.manual_seed(42)
    rows = rows_for('train')
    y = torch.tensor([r['action'] for r in rows],dtype=torch.float32)
    centers,groups = group_targets(y)
    model = SpatialFlow().cuda()
    model.means.copy_(centers)
    opt = torch.optim.AdamW(model.parameters(),lr=.0006,weight_decay=.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt,.0006,epochs=1,
        steps_per_epoch=(len(rows)+BATCH-1)//BATCH,pct_start=.07,div_factor=5,final_div_factor=5)
    ck = WORK/'head.pt'
    start = 0
    fingerprint = hashlib.sha256((version(rows)+str([SHIFT,SCALE,K,BATCH])).encode()+y.numpy().tobytes()).hexdigest()
    if ck.exists():
        state = torch.load(ck,map_location='cpu',weights_only=True)
        if state['fingerprint']!=fingerprint:
            raise ValueError('Training data changed')
        model.load_state_dict(state['model'])
        start = state['seen']
        if start==len(rows):
            return
        opt.load_state_dict(state['optimizer'])
        schedule.load_state_dict(state['schedule'])
        torch.cuda.set_rng_state(state['rng'])
    begin = time.monotonic()
    for offset,features,batch in blocks('train',rows,start):
        metrics = []
        for j in range(0,len(batch),BATCH):
            idx = slice(offset+j,offset+min(j+BATCH,len(batch)))
            opt.zero_grad(set_to_none=True)
            flow,aux = model.objective(features[j:j+BATCH],y[idx].cuda(),groups[idx].cuda())
            (flow+.5*aux).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            schedule.step()
            metrics.append((flow.item(),aux.item()))
        seen = offset+len(batch)
        print(seen, 'flow, aux',np.mean(metrics,0),'seconds',round(time.monotonic()-begin,1),flush=True)
        if seen%(8*CHUNK)==0 or seen==len(rows):
            torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),schedule=schedule.state_dict(),
                            rng=torch.cuda.get_rng_state(),seen=seen,length=len(rows),fingerprint=fingerprint),
                       WORK/'head.tmp')
            os.replace(WORK/'head.tmp',ck)
    atomic(WORK/'trained.json',json.dumps(dict(epochs=1,seen=len(rows),fingerprint=fingerprint)))


def load_head(device='cuda'):
    state = torch.load(WORK/'head.pt',map_location='cpu',weights_only=True)
    if state['seen']!=state['length']:
        raise RuntimeError('Incomplete training')
    model = SpatialFlow()
    model.load_state_dict(state['model'])
    return model.eval().to(device)


def self_test():
    rows = rows_for('train')
    y = torch.tensor([r['action'] for r in rows],dtype=torch.float32)
    means,groups = group_targets(y)
    net = SpatialFlow()
    net.means.copy_(means)
    features = torch.randn(2,10,18,2048)
    loss,aux = net.objective(features,y[:2],groups[:2])
    (loss+.5*aux).backward()
    for module in [net.project,net.prior,net.correct]:
        assert torch.isfinite(torch.nn.utils.clip_grad_norm_(module.parameters(),1)) and any(
            p.grad.abs().sum()>0 for p in module.parameters())
    pred = net.sample(features,torch.randn(2,128))
    assert pred.shape==(2,32,4) and torch.isfinite(pred).all()
    assert torch.allclose(y,denorm(norm(y)),atol=1e-6)
    print(len(rows),'examples',len(means),'groups, gradients and sampling OK')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test',action='store_true')
    torch.set_num_threads(2)
    if parser.parse_args().self_test:
        self_test()
    else:
        train()
