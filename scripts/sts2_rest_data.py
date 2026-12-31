"""Historical pixel crops for training-only low-health outcome prediction."""
import json,torch
import numpy as np
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from sts2_lab import LAB,read,stream,sha
from sts2_unified_cache import DATA,small
ROOT=LAB/'recovery'
ROOT.mkdir(exist_ok=True)
def region(image):
    w,h=image.size
    return np.array(image.crop((round(172*w/1920),round(15*h/1080),round(298*w/1920),round(63*h/1080))).convert('RGB').resize((112,40)))
def meta(path):
    state=path.with_suffix('.state').read_text().splitlines()
    a=state[0].split()
    buttons=[list(map(int,v.split()[-2:])) for v in state if v.startswith('NRestSiteButton:')]
    return int(a[3]),len(buttons)==2 and not any(v.startswith(('NProceed','map:','card:')) for v in state),a[2]=='RestSiteRoom'
def get(p):
    with Image.open(p) as im:return region(im)
def collect(split):
    if split=='pilot':
        paths=[p.with_suffix('.png') for p in sorted((DATA/'flow-pilot').glob('batch-*/*/*.state'))
               if p.with_suffix('.png').exists() and 'RestSiteRoom' in p.read_text().splitlines()[0]]
    else:paths=[DATA/r['image'] for r in read(split)]
    with ThreadPoolExecutor(5) as pool:
        info=torch.tensor(list(pool.map(meta,paths)))
        ids=torch.arange(len(paths))
        if split=='train':
            gen=torch.Generator().manual_seed(2524)
            ids=torch.unique(torch.cat([torch.randperm(len(paths),generator=gen)[:2200],ids[info[:,2]==1]]))
        crops=list(pool.map(get,[paths[i] for i in ids.tolist()]))
        if split=='pilot':
            def rgb(path):
                with Image.open(path) as im:return small(im)
            x=torch.tensor(np.stack(list(pool.map(rgb,paths))))
        else:
            x=torch.cat([torch.nn.functional.avg_pool2d(a.permute(0,3,1,2).float(),3).byte().permute(0,2,3,1) for a,b,c in stream(split)])
        if split=='pilot':x=torch.nn.functional.avg_pool2d(x.permute(0,3,1,2).float(),3).byte().permute(0,2,3,1)
    torch.save(dict(x=x[ids],hud=torch.tensor(np.stack(crops)),meta=info[ids],paths=[str(paths[i].relative_to(DATA)) for i in ids.tolist()]),ROOT/(split+'.pt'))
    print(split,len(ids),info[ids,1].sum().item(),flush=True)
def extra():
    # Historical self-play screens. Do not use any of the held-out pilot runs here.
    from collections import defaultdict
    by=defaultdict(list)
    for p in sorted((DATA/'flow-pilot').glob('batch-*/*/*.state')):
        if p.parent.name not in ('2A2799E7DB2','9RW2TK46F8A','4N7M3T8L2C6','EBA205A3164','18D794DB1A5'):continue
        t=p.read_text().splitlines()[0].split()
        hp=int(t[3])
        if not 0<hp<55 or t[2]=='RestSiteRoom':continue
        image=p.with_suffix('.png')
        if image.exists():by[hp].append(image)
    import random
    rnd=random.Random(84)
    items=[(p,hp) for hp,v in by.items() for p in rnd.sample(v,min(16,len(v)))]
    with ThreadPoolExecutor(4) as pool:
        crops=np.stack(list(pool.map(get,[p for p,_ in items])))
    torch.save(dict(hud=torch.tensor(crops),hp=torch.tensor([hp for _,hp in items])),ROOT/'extra.pt')
    print('extra',len(items),flush=True)

if __name__=='__main__':
    torch.set_num_threads(2)
    extra()
    for split in ['pilot','train','val','test']:collect(split)
