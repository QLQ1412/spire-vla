"""Reusable frozen Qwen vision features for a screenshot-only spatial flow head."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import random
import shutil
import time

import torch
from PIL import Image
from sts2_flow_eval import split, seeds, DATA, OUT, atomic

ROOT = DATA.parents[1]
MODEL = ROOT/'models/Qwen3.5-2B'
WORK = ROOT/'outputs/sts2-spatial'
SIZE = 576, 320
GRID = 10, 18
CHUNK = 128


def rows_for(name):
    if name in ('train','val'):
        rows = split(name)
        if name=='train':
            pairs = json.loads((ROOT/'outputs/sts2-audit/audit.json').read_bytes())['train']['duplicate_png']
            excluded = {r['path'] for group in pairs.values() for r in group}
            rows = [r for r in rows if r['image'] not in excluded]
            random.Random(42).shuffle(rows)
        return rows
    raw = (OUT/'holdout.jsonl').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=json.loads((OUT/'holdout-report.json').read_bytes())['sha256']:
        raise ValueError('Test data changed')
    rows = list(map(json.loads,raw.splitlines()))
    if seeds(rows) & (seeds(split('train')) | seeds(split('val'))):
        raise ValueError('Test leakage')
    return rows


def read_rgb(path):
    if isinstance(path,Image.Image):
        im=path if path.mode=='RGB' else path.convert('RGB')
        return im.resize(SIZE,Image.Resampling.LANCZOS)
    with Image.open(path) as im:
        return im.convert('RGB').resize(SIZE,Image.Resampling.LANCZOS)


def encoder(device,*,static=False,dtype=torch.float32):
    from transformers import AutoProcessor, AutoModelForImageTextToText
    proc = AutoProcessor.from_pretrained(MODEL, local_files_only=True).image_processor
    vision = AutoModelForImageTextToText.from_pretrained(
        MODEL,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').model.visual
    vision.to(device=device,dtype=dtype).eval().requires_grad_(False)
    graph=None
    if static:
        from sts2_online_graph import fixed_vision
        graph=fixed_vision(vision,proc,SIZE,GRID,device)

    @torch.inference_mode()
    def embed(images):
        batch = proc(images=images,return_tensors='pt')
        grids = batch['image_grid_thw']
        if grids.tolist()!=[[1,2*GRID[0],2*GRID[1]]]*len(images):
            raise ValueError(f'Unexpected grid {grids}')
        pixels=batch['pixel_values'].to(device,dtype)
        if graph is not None and graph.enabled and len(images)==1:
            visual=graph(pixels)
        else:
            visual=vision(pixels,grid_thw=grids.to(device)).pooler_output
        return visual.reshape(len(images),*GRID,2048).bfloat16()
    embed.graph=graph
    return embed


def version(rows):
    # A different ordering or source model requires its own cache.
    key = dict(images=[r['image'] for r in rows],size=SIZE,chunk=CHUNK,grid=GRID,
               model=MODEL.name,dtype='fp32-to-bf16',weights=[(p.name,p.stat().st_size,p.stat().st_mtime_ns)
                                         for p in sorted(MODEL.glob('*.safetensors'))])
    return hashlib.sha256(json.dumps(key).encode()).hexdigest()


def cache_dir(name,rows):
    return WORK/'features'/(name+'-'+version(rows)[:16])


def cache(encode,name,batch):
    rows = rows_for(name)
    folder = cache_dir(name,rows)
    folder.mkdir(exist_ok=True,parents=True)
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=3) as pool:
        for offset in range(0,len(rows),CHUNK):
            path = folder/f'{offset:06}.pt'
            if path.exists():
                continue
            if shutil.disk_usage(folder).free < 20_000_000_000:
                raise RuntimeError('Disk reserve')
            items = rows[offset:offset+CHUNK]
            images = pool.map(read_rgb,[DATA/r['image'] for r in items])
            chunks = []
            for i in range(0,len(items),batch):
                imgs = [next(images) for _ in items[i:i+batch]]
                chunks.append(encode(imgs).cpu())
            features = torch.cat(chunks)
            if not torch.isfinite(features).all():
                raise ValueError('Nonfinite features')
            tmp = path.with_suffix('.tmp')
            torch.save(dict(features=features,images=[r['image'] for r in items]),tmp)
            os.replace(tmp,path)
            print(name,offset+len(items),len(rows),round(time.monotonic()-start,1),
                  'peak MiB',round(torch.cuda.max_memory_reserved()/2**20),flush=True)
    atomic(folder/'complete.json',json.dumps(dict(version=version(rows),length=len(rows))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('splits',nargs='+',choices=['train','val','test'])
    parser.add_argument('--batch',type=int,default=4)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    encode = encoder('cuda')
    if args.check:
        imgs = [read_rgb(DATA/r['image']) for r in rows_for(args.splits[0])[:args.batch]]
        together = encode(imgs)
        alone = encode(imgs[0:1])
        cosine = torch.cosine_similarity(together[0].float().flatten(),alone.float().flatten(),0)
        print('shape',together.shape,'single/batch cosine',float(cosine),
              'peak MiB',round(torch.cuda.max_memory_reserved()/2**20))
        assert cosine>.99
        return
    for name in args.splits:
        cache(encode,name,args.batch)


if __name__=='__main__':
    main()
