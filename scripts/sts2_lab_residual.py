"""Lightweight residual over the policy's visual proposal features."""
import torch
from torch import nn

class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.head=nn.Sequential(nn.LayerNorm(96),nn.Linear(96,32),nn.SiLU())
        self.ctx=nn.Sequential(nn.LayerNorm(160),nn.Linear(160,32),nn.SiLU())
        self.out=nn.Sequential(nn.Linear(68,48),nn.SiLU(),nn.Linear(48,1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)
    def forward(self,h,local,xy):
        ctx=self.ctx(h)[:,None,:].expand(-1,local.size(1),-1)
        return self.out(torch.cat((ctx,self.head(local),xy*3),-1)).squeeze(-1)
