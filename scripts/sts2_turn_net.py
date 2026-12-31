"""A lightweight action-conditioned outcome model. Does not consume state labels at inference."""
import torch
from torch import nn
from torch.nn import functional as F
from sts2_recovery_net import layer

class Effects(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.screen=nn.Sequential(layer(3,16,2),layer(16,24,2),layer(24,32,2),layer(32,48,2),
            nn.AdaptiveAvgPool2d((3,6)),nn.Flatten(),nn.Dropout(.15),nn.Linear(864,96),nn.SiLU())
        self.local=nn.Sequential(layer(3,16),layer(16,24,2),layer(24,32,2),layer(32,40,2),
            nn.AdaptiveAvgPool2d((3,3)),nn.Flatten(),nn.Dropout(.1),nn.Linear(360,64),nn.SiLU())
        self.readout=nn.Sequential(nn.Linear(228,128),nn.LayerNorm(128),nn.SiLU(),nn.Dropout(.15),
            nn.Linear(128,64),nn.SiLU(),nn.Linear(64,7))
        y,x=torch.meshgrid(torch.linspace(-1,1,40),torch.linspace(-1,1,40),indexing='ij')
        uv=torch.stack([x,y],-1)
        self.register_buffer('offset',torch.stack([uv*torch.tensor([.049,.112])+torch.tensor([0.,-.044]),
                                                  uv*torch.tensor([.155,.24])+torch.tensor([0.,-.085])]))
    def forward(self,image,xy):
        # [B,216,384,3] and [B,K,4], in normalized viewport coordinates
        b,k,_=xy.shape
        x=image.permute(0,3,1,2).float()/127.5-1
        context=self.screen(F.avg_pool2d(x,2))[:,None].expand(-1,k,-1)
        if self.mode=='scene':
            f=x.new_zeros((b,k,132))
        else:
            grid=xy.reshape(b,k,2,1,1,2)+self.offset
            patches=F.grid_sample(x,grid.reshape(b,k*80,40,2)*2-1,align_corners=False,padding_mode='border')
            patches=patches.view(b,3,k*2,40,40).transpose(1,2).reshape(b*k*2,3,40,40)
            f=torch.cat([self.local(patches).reshape(b,k,128),xy*2-1],-1)
        return self.readout(torch.cat([context,f],-1))
