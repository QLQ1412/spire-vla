"""Isolated frozen 4B vision feature experiment on the existing audited seed."""
import os,time,json,hashlib
from pathlib import Path
import torch,numpy as np
import torch.nn.functional as F
from PIL import Image

BASE=Path(__file__).resolve().parents[1]
MODEL=BASE/'models/Qwen3.5-4B'
OUT=BASE/'outputs/sts2-unified/qwen4b-probe'
OUT.mkdir(parents=True,exist_ok=True)

def encode_rows(rows,tag,model=MODEL,dim=2560):
    from sts2_unified_cache import DATA,small
    from sts2_spatial_cache import read_rgb
    from transformers import AutoProcessor,AutoModelForImageTextToText
    dest=OUT/(tag+'.pt')
    digest=hashlib.sha256(json.dumps([r['image'] for r in rows]).encode()).hexdigest()
    if dest.exists():
        obj=torch.load(dest,weights_only=True,map_location='cpu')
        if obj['digest']==digest:return obj
    proc=AutoProcessor.from_pretrained(model,local_files_only=True).image_processor
    t=time.monotonic()
    vision=AutoModelForImageTextToText.from_pretrained(
        model,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').model.visual
    vision.float().cuda().eval().requires_grad_(False)
    print('loaded_s',round(time.monotonic()-t,2),'vram_mib',round(torch.cuda.max_memory_reserved()/2**20),flush=True)
    xs=[];qs=[];ys=[]
    with torch.inference_mode():
        for i,r in enumerate(rows):
            with Image.open(DATA/r['image']) as im:
                xs.append(torch.from_numpy(small(im)))
                batch=proc(images=[read_rgb(im)],return_tensors='pt')
            z=vision(batch['pixel_values'].cuda().float(),
                     grid_thw=batch['image_grid_thw'].cuda()).pooler_output
            assert z.shape==(180,dim),z.shape
            qs.append(z.reshape(10,18,dim).half().cpu())
            ys.append(r['action'])
            if i==0:print(tag,'first_image_s',round(time.monotonic()-t,2),flush=True)
            if (i+1)%100==0:print(tag,i+1,'seconds',round(time.monotonic()-t),flush=True)
    obj=dict(digest=digest,x=torch.stack(xs),q=torch.stack(qs),y=torch.tensor(ys))
    torch.save(obj,dest.with_suffix('.tmp'))
    os.replace(dest.with_suffix('.tmp'),dest)
    print(tag,'done',len(rows),'vram_mib',round(torch.cuda.max_memory_reserved()/2**20),flush=True)
    return obj

def main():
    import sys
    sys.path.insert(0,str(BASE/'scripts'))
    from sts2_seed_fit import SEED
    from sts2_unified_cache import read
    from sts2_unified import selected,measure
    torch.manual_seed(42)
    torch.set_num_threads(3)
    rows=[r for r in map(json.loads,(BASE/'outputs/sts2-unified/expansion/train.jsonl').read_bytes().splitlines())
          if r['seed']==SEED]
    val=read('val')
    print('rows',len(rows),len(val),flush=True)
    train=encode_rows(rows,'train')
    test=encode_rows(val,'val')
    q=F.normalize(train['q'].cuda().float().reshape(-1,2560),dim=-1)
    mu=q.mean(0)
    projection_path=OUT/'projection-whitened.pt'
    if projection_path.exists():
        proj=torch.load(projection_path,weights_only=True,map_location='cuda')
    else:
        _,singular,basis=torch.pca_lowrank(q-mu,q=256,center=False,niter=2)
        proj=dict(mean=mu,matrix=basis/(singular.square()/len(q)).clamp_min(1e-8).sqrt())
        torch.save({k:v.cpu() for k,v in proj.items()},projection_path)
    def values(a):
        z=a['q'].cuda().float()
        z=((F.normalize(z,dim=-1)-proj['mean'])@proj['matrix']).clamp(-8,8).half()
        return a['x'].cuda(),z,a['y'].cuda()
    tr=values(train);va=values(test)
    net=selected('supervised').eval().requires_grad_(False)
    for m in [net.fuse,net.fine,net.down,net.release,net.query,net.modulate,net.relational,net.global_pool]:
        m.requires_grad_(True)
    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=.00012)
    best=-1e9
    for ep in range(51):
        if ep:
            for ids in torch.randperm(len(tr[0]),device='cuda').split(24):
                opt.zero_grad(set_to_none=True)
                loss,_=net.loss(*(v[ids] for v in tr))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
        if ep%5:continue
        a,b=measure(net,tr)[0],measure(net,va)[0]
        print(ep,a['hit'],b['hit'],b['rejected'],flush=True)
        score=a['score']+.45*b['score']
        if score>best and not a['rejected'] and not b['rejected'] and b['click_hit']>=200:
            best=score
            torch.save(net.state_dict(),OUT/'model-matched.pt')
            (OUT/'result-matched.json').write_text(json.dumps(dict(epoch=ep,train=a,val=b,score=score,
                peak_mib=round(torch.cuda.max_memory_reserved()/2**20)),indent=2))

if __name__=='__main__':main()
