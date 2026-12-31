"""An extra spatial click proposal learned from screen transitions with a health gain.
Inference sees a full RGB thumbnail and an image crop. No HUD text decoding.
"""
import torch
from torch import nn
from torch.nn import functional as F

def layer(a,b,stride=1):
    return nn.Sequential(nn.Conv2d(a,b,3,stride,1,bias=False),nn.BatchNorm2d(b),nn.SiLU())

class RecoveryNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.locator=nn.Sequential(layer(3,16),layer(16,24,2),layer(24,32,2),
            layer(32,48),layer(48,48),nn.Conv2d(48,1,1))
        self.screen=nn.Sequential(layer(3,12,2),layer(12,24,2),layer(24,24,2),
            nn.AdaptiveAvgPool2d((5,9)),nn.Flatten(),nn.Dropout(.18),nn.Linear(1080,1))
        self.utility=nn.Sequential(layer(3,12),layer(12,16,2),layer(16,24,2),layer(24,32,2),
            nn.AdaptiveAvgPool2d((3,10)),nn.Flatten(),nn.Dropout(.18),nn.Linear(960,64),
            nn.SiLU(),nn.Linear(64,1))
        y,x=torch.meshgrid((torch.arange(18)+.5)/18,(torch.arange(32)+.5)/32,indexing='ij')
        self.register_buffer('grid',torch.stack([x,y],-1).reshape(-1,2))
    def locate(self,x):
        rgb=x.permute(0,3,1,2).float()/127.5-1
        z=self.locator(rgb).flatten(1)
        peak,idx=z.max(1)
        # Restrict soft-argmax to the mode, never interpolate between buttons.
        dist=((self.grid[None]-self.grid[idx,None])*z.new_tensor([32,18])).norm(dim=-1)
        xy=(z.masked_fill(dist>1.6,-1e4)*1.5).softmax(1)@self.grid
        scene=self.screen(rgb).flatten()
        return torch.minimum(peak,scene),xy,z,scene
    def value(self,x):
        return self.utility(x.permute(0,3,1,2).float()/127.5-1).flatten()

class SpatialPrototype(RecoveryNet):
    """Share the trained scene/utility paths and match a normalized positive prototype."""
    def __init__(self):
        super().__init__()
        del self.locator
        self.register_buffer('template',torch.zeros(1,3,17,23))
        y,x=torch.meshgrid((torch.arange(72)+.5)/72,(torch.arange(128)+.5)/128,indexing='ij')
        self.grid=torch.stack([x,y],-1).reshape(-1,2)
    @torch.no_grad()
    def learn(self,frames,points):
        x=frames.permute(0,3,1,2).float()
        y,u=torch.meshgrid(torch.arange(-8,9,device=x.device),torch.arange(-11,12,device=x.device),indexing='ij')
        uv=points[:,None,None]+torch.stack([u/128,y/72],-1)
        patch=F.grid_sample(x,uv*2-1,align_corners=False)
        z=patch-patch.mean((1,2,3),keepdim=True)
        average=F.normalize(z.flatten(1)).mean(0)
        self.template.copy_((average/average.norm()).reshape_as(self.template))
    def locate(self,x):
        rgb=x.permute(0,3,1,2).float()
        gate=self.screen(rgb/127.5-1).flatten()
        # Contrast normalization makes a global illumination change cancel.
        pool=lambda x:F.avg_pool2d(x.sum(1,keepdim=True),(17,23),1,(8,11),divisor_override=1)
        norm=(pool(rgb.square())-pool(rgb).square()/self.template.numel()).clamp_min(1).sqrt()
        sim=F.conv2d(rgb,self.template,padding=(8,11))/norm
        logits=(sim.flatten(1)-.70)*20
        best=logits.amax(1)
        xy=(logits*5).softmax(1)@self.grid
        return torch.minimum(best,gate),xy,logits,gate

def load(path,device='cuda'):
    obj=torch.load(path,map_location='cpu',weights_only=True)
    net=SpatialPrototype() if obj.get('format')=='prototype' else RecoveryNet()
    net.load_state_dict(obj['model'])
    return net.to(device).eval().requires_grad_(False)
