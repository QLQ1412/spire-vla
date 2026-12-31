"""Single screenshot visual features and executed in-game action labels."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs'/'sts2-pixels'
BASE=ROOT/'models'/'Qwen3.5-2B'
DATA=ROOT/'data'/'sts2-validation'

def encoder():
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
    from transformers import AutoConfig
    from safetensors import safe_open
    config=AutoConfig.from_pretrained(BASE,local_files_only=True).vision_config
    config._attn_implementation='sdpa'
    net=Qwen3_5VisionModel(config)
    prefix='model.visual.'
    with safe_open(str(next(BASE.glob('*.safetensors'))),framework='pt') as f:
        weights={k[len(prefix):]:f.get_tensor(k) for k in f.keys() if k.startswith(prefix)}
    net.load_state_dict(weights,strict=True,assign=True)
    return net.to('cuda',torch.bfloat16).eval()

@torch.no_grad()
def encode(net,images):
    x=torch.from_numpy(np.stack([np.asarray(im.convert('RGB').resize((512,288),Image.Resampling.BICUBIC)) for im in images])).cuda()
    x=x.float()/127.5-1
    x=x.reshape(-1,9,2,16,16,2,16,3).permute(0,1,4,2,5,7,3,6)
    x=x.unsqueeze(6).expand(-1,-1,-1,-1,-1,-1,2,-1,-1).reshape(-1,1536)
    grid=torch.tensor([[1,18,32]]*len(images),device='cuda')
    return net(x.bfloat16(),grid_thw=grid).pooler_output.reshape(len(images),144,2048)

def rows():
    for marker in sorted(DATA.glob('*.whole.txt')):
        d=DATA/marker.read_text().strip()
        if json.loads((d/'audit.json').read_text())['missing']: continue
        for r in map(json.loads,(d/'episode.jsonl').read_bytes().splitlines()):
            pts=r['trajectory']
            down=next(i for i,t in enumerate(pts) if t[-1]=='down')
            drag=len(r['controls'])==2
            a=np.array([t[1:3] for t in pts[down:]])
            path=np.stack([np.interp(np.linspace(0,len(a)-1,16),np.arange(len(a)),v) for v in a.T],1)
            yield dict(image=str(d/r['image']),seed=r['seed'],drag=int(drag),path=path.tolist())

if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    samples=list(rows())
    print(len(samples),flush=True)
    net=encoder()
    chunks=[]
    for i in range(0,len(samples),4):
        chunks.append(encode(net,[Image.open(s['image']) for s in samples[i:i+4]]).cpu())
        if i%80==0: print(i,flush=True)
    torch.save((torch.cat(chunks),samples),OUT/'features.pt')
