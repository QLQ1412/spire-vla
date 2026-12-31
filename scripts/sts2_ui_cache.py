"""Prepare screen-only inputs for routing and small clickable targets."""
import hashlib,json,os,random,sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image
import numpy as np
from sts2_ground_cache import BASE,DATA,OUT,rows_for,key,atomic

UI=BASE/'ui'
UI.mkdir(exist_ok=True)
SUP=OUT.parent/'sts2-supplement'

def ui_rows(name):
    if name=='test':return rows_for('test')
    if name=='suppval':
        return list(map(json.loads,(SUP/'act1-val.jsonl').read_bytes().splitlines()))
    rows=rows_for(name)
    if name=='train':
        extra=list(map(json.loads,(SUP/'act1-train.jsonl').read_bytes().splitlines()))
        allowed={Path(r['image']).parent for r in rows}
        if any(Path(r['image']).parent not in allowed for r in extra):
            raise ValueError('Training directory mismatch')
        rows.extend(extra)
        random.Random(122).shuffle(rows)
    return rows

def thumbnail(path):
    if isinstance(path,Image.Image):
        im=path if path.mode=='RGB' else path.convert('RGB')
        return np.array(im.resize((256,144),Image.Resampling.BILINEAR))
    with Image.open(path) as im:
        return np.array(im.convert('RGB').resize((256,144),Image.Resampling.BILINEAR))

def cache(name):
    rows=ui_rows(name)
    folder=UI/(name+'-'+key(rows)[:16])
    folder.mkdir(exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        for i in range(0,len(rows),256):
            path=folder/f'{i:06}.npy'
            if path.exists():continue
            x=np.stack(list(pool.map(thumbnail,[DATA/r['image'] for r in rows[i:i+256]])))
            with path.with_suffix('.tmp').open('wb') as f:np.save(f,x,allow_pickle=False)
            os.replace(path.with_suffix('.tmp'),path)
            print(name,i+len(x),len(rows),flush=True)
    atomic(folder/'complete.json',json.dumps(dict(key=key(rows),length=len(rows))))

if __name__=='__main__':
    for name in sys.argv[1:]:cache(name)
