"""Fixed camera resolution inference. Training and variable batches stay eager."""
import torch
from PIL import Image
from sts2_lab import integrate


class Replay:
    """Serial inference only. Never return graph-owned history to the actor."""
    @torch.inference_mode()
    def __init__(self,forward,*args):
        self.inputs=[x.clone() for x in args]
        self.forward=forward
        self.enabled=True
        side=torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                forward(*self.inputs)
        torch.cuda.current_stream().wait_stream(side)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.output=forward(*self.inputs)

    def __call__(self,*args):
        for buf,src in zip(self.inputs,args,strict=True):
            if buf.shape!=src.shape or buf.dtype!=src.dtype or buf.device!=src.device:
                raise ValueError('Unexpected input for captured inference')
            buf.copy_(src)
        self.graph.replay()
        return self.output.clone()


@torch.inference_mode()
def fixed_flow(net):
    from sts2_spatial_flow import SCALE,SHIFT
    x=net.basis.new_zeros((1,160))
    xy=x.new_tensor([[.45,.84,.67,.35]])
    constants=(x.new_tensor(SCALE),x.new_tensor(SHIFT))
    def render(h,target):
        return integrate(net,h,target,16,normalization=constants)
    graph=Replay(render,x,xy)
    if not torch.equal(integrate(net,x,xy,16),graph(x,xy)):
        raise RuntimeError('Flow graph differs from reference')
    return graph


@torch.inference_mode()
def fixed_vision(vision,processor,size,grid,device):
    """Precompute position terms for one image. Keep SDPA split lengths on CPU."""
    from transformers.vision_utils import (get_vision_interpolation_indices_and_weights,
        get_vision_position_ids,get_vision_attention_seqlens)
    batch=processor(images=[Image.new('RGB',size,(64,112,87))],return_tensors='pt')
    pixels=batch['pixel_values'].to(device,vision.dtype)
    shape=batch['image_grid_thw'].to(device)
    if shape.tolist()!=[[1,2*grid[0],2*grid[1]]] or vision.config._attn_implementation!='sdpa':
        return None
    idx,weight=get_vision_interpolation_indices_and_weights(
        shape,num_grid_per_side=vision.num_grid_per_side,mode=vision.interpolation_mode,
        align_corners=vision.interpolation_align_corners,spatial_merge_size=vision.config.spatial_merge_size,kwargs={})
    ids=get_vision_position_ids(shape,vision.spatial_merge_size,kwargs={})
    lengths,max_len=get_vision_attention_seqlens(shape,vision.config,kwargs={})
    lengths=lengths.cpu()
    pos=(vision.pos_embed(idx)*weight[:,:,None]).sum(1).to(vision.dtype)
    rotation=vision.rotary_pos_emb(vision.patch_embed(pixels)+pos,ids)
    def forward(inputs):
        hidden=vision.patch_embed(inputs)+pos
        for block in vision.blocks:
            hidden=block(hidden,cu_seqlens=lengths,max_seqlen=max_len,position_embeddings=rotation)
        return vision.merger(hidden)
    expected=vision(pixels,grid_thw=shape).pooler_output
    if not torch.equal(expected,forward(pixels)):
        return None
    graph=Replay(forward,pixels)
    return graph if torch.equal(expected,graph(pixels)) else None
