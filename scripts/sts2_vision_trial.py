"""Pilot LoRA on the final two Qwen vision blocks with one frozen unified policy."""
import json,math,random,os
import torch
from torch import nn
from torch.nn.utils import parametrize
from transformers import AutoProcessor,AutoModelForImageTextToText
from sts2_spatial_cache import MODEL,read_rgb,GRID,DATA
from sts2_unified import ROOT,read,selected,measure,small,atomic
from sts2_fusion_cache import projection,project
from PIL import Image
import numpy as np

DEST=ROOT/'vision-trial'
DEST.mkdir(exist_ok=True)


class Update(nn.Module):
    def __init__(self,layer):
        super().__init__()
        self.A=nn.Parameter(torch.empty(8,layer.in_features))
        self.B=nn.Parameter(torch.zeros(layer.out_features,8))
        nn.init.kaiming_uniform_(self.A,a=math.sqrt(5))

    def forward(self,w):
        return w+2*(self.B@self.A)


def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    proc=AutoProcessor.from_pretrained(MODEL,local_files_only=True).image_processor
    vision=AutoModelForImageTextToText.from_pretrained(MODEL,local_files_only=True,dtype=torch.bfloat16,
            attn_implementation='sdpa').model.visual.float().eval().requires_grad_(False)
    adapters=nn.ModuleList()
    for block in vision.blocks[-2:]:
        for layer in (block.attn.qkv,block.attn.proj):
            u=Update(layer)
            parametrize.register_parametrization(layer,'weight',u)
            adapters.append(u)
    vision.cuda()
    policy=selected('supervised').requires_grad_(False)
    proj=projection()
    optimizer=torch.optim.AdamW(adapters.parameters(),lr=0.00015)
    train=random.Random(42).sample(read('train'),1024)
    val=read('val')
    def batches(rows):
        for i in range(0,len(rows),6):
            group=rows[i:i+6]
            images=[]
            rgb=[]
            for r in group:
                with Image.open(DATA/r['image']) as im:
                    images.append(read_rgb(im))
                    rgb.append(small(im))
            batch=proc(images=images,return_tensors='pt')
            grid=batch['image_grid_thw']
            assert grid.tolist()==[[1,2*GRID[0],2*GRID[1]]]*len(group)
            v=vision(batch['pixel_values'].cuda().float(),grid_thw=grid.cuda()).pooler_output
            q=project(v.reshape(len(group),*GRID,2048).to(torch.bfloat16),proj).half()
            yield torch.from_numpy(np.stack(rgb)).cuda(),q,torch.tensor([r['action'] for r in group],device='cuda')
    @torch.inference_mode()
    def evaluate():
        tensors=[torch.cat(parts) for parts in zip(*batches(val))]
        return measure(policy,tensors)[0]
    before=evaluate()
    print('before',before,flush=True)
    for step,(x,q,y) in enumerate(batches(train)):
        optimizer.zero_grad(set_to_none=True)
        loss,_=policy.loss(x,q,y)
        loss.backward()
        norm=nn.utils.clip_grad_norm_(adapters.parameters(),1.,error_if_nonfinite=True)
        if step==0 and not norm.item()>0:raise ValueError('No gradients')
        optimizer.step()
        if step%25==0:print(step,loss.item(),norm.item(),flush=True)
    after=evaluate()
    summary=dict(before=before,after=after,n_train=len(train),rank=8,params=sum(p.numel() for p in adapters.parameters()),
                 peak_mib=round(torch.cuda.max_memory_reserved()/2**20))
    print(summary,flush=True)
    if after['score']>before['score']:
        torch.save(adapters.state_dict(),DEST/'candidate.tmp')
        os.replace(DEST/'candidate.tmp',DEST/'candidate.pt')
    atomic(DEST/'result.json',json.dumps(summary,indent=2))


if __name__=='__main__':main()
