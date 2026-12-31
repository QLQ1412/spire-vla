"""Prepare one-step outcomes from executed card drags, split by game seed."""
import torch,json,math
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from sts2_transition_audit import DATA,ROOT
from sts2_unified_cache import small
from collections import Counter
def split(seed):
    if seed in ['D13B67C1AF1','AAEE3592132']:return 'test'
    if seed in ['7Q4C8TA26XZ']:return 'val'
    return 'train'
def cases():
    for turn in map(json.loads,(ROOT/'turns.jsonl').read_bytes().splitlines()):
        for i,r in enumerate(turn['steps']):
            if r['action']=='end' or not r['progress']:continue
            a,b=r['before'],r['after']
            if a['turn']!=b['turn'] or len(a['enemy'])<1 or a['energy']<0:continue
            if not set(b['enemy']).issubset(a['enemy']):continue
            if not -5<=r['damage']<=150 or not -20<=r['shield']<=100:continue
            final=turn['closed'] and not turn['won'] and i==len(turn['steps'])-2 and turn['steps'][-1]['action']=='end'
            target=[float(r['damage']>0),float(r['shield']>0),float(a['energy']>b['energy']),
                min(1.,max(0,r['damage']/20)),min(1.,max(0,r['shield']/12)),
                float(turn['loss']>0),min(1.,turn['loss']/16)]
            yield dict(path=r['image'],xy=r['xy'],target=target,final=final,seed=turn['seed'],turn=turn['turn'],
                valid=turn['closed'] and not turn['won'],floor=turn['floor'])
def image(path):
    with Image.open(DATA/path) as im:return torch.from_numpy(small(im))
def create():
    torch.set_num_threads(2)
    rows=list(cases())
    print('raw',Counter(split(r['seed']) for r in rows),flush=True)
    for name in ['val','test','train']:
        selected=[r for r in rows if split(r['seed'])==name]
        print(name,len(selected),flush=True)
        d={k:torch.tensor([r[k] for r in selected]) for k in ('xy','target','final','valid')}
        d['image']=torch.empty((len(selected),216,384,3),dtype=torch.uint8)
        with ThreadPoolExecutor(4) as pool:
            for i,x in enumerate(pool.map(image,[r['path'] for r in selected])):
                d['image'][i].copy_(x)
        d['paths']=[r['path'] for r in selected]
        torch.save(d,ROOT/(name+'.pt'))
        print(name,int(d['final'].sum()),int(d['valid'].sum()),flush=True)
if __name__=='__main__':create()
