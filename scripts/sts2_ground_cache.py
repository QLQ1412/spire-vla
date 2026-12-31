"""Local image features and training-only supervision for mouse grounding."""
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,os,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
from sts2_flow_eval import DATA,OUT,atomic,split

BASE=OUT.parent/'sts2-grounded'
BASE.mkdir(parents=True,exist_ok=True)

def rows_for(name):
    if name=='finish':
        sup=OUT.parent/'sts2-supplement'
        allowed={Path(r['image']).parent for r in rows_for('train')}
        ids={r['image'] for r in map(json.loads,(sup/'provenance-train.jsonl').read_bytes().splitlines())
             if r['outcome']=='combat_finish' and r['source']=='teacher_mouse'}
        rows=[r for r in map(json.loads,(sup/'act1-train.jsonl').read_bytes().splitlines()) if r['image'] in ids]
        if any(Path(r['image']).parent not in allowed for r in rows) or len(ids)!=len(rows):
            raise ValueError('Unexpected finishing samples')
        return rows
    if name=='test':
        data=(OUT/'holdout.jsonl').read_bytes()
        if hashlib.sha256(data).hexdigest()!=json.loads((OUT/'holdout-report.json').read_bytes())['sha256']:
            raise ValueError('test manifest changed')
        return list(map(json.loads,data.splitlines()))
    rows=split(name)
    if name=='train':
        import random
        groups=json.loads((OUT.parent/'sts2-audit/audit.json').read_bytes())['train']['duplicate_png']
        excluded={r['path'] for g in groups.values() for r in g}
        rows=[r for r in rows if r['image'] not in excluded]
        random.Random(42).shuffle(rows)
    return rows

def crop(path):
    if isinstance(path,Image.Image):
        im=path if path.mode=='RGB' else path.convert('RGB')
    else:
        with Image.open(path) as raw:
            im=raw.convert('RGB')
    w,h=im.size
    hand=im.crop((0,round(.763*h),w,h)).resize((480,64),Image.Resampling.BILINEAR)
    board=im.crop((round(w*.5),round(h*.2),w,round(h*.8))).resize((240,160),Image.Resampling.BILINEAR)
    return np.concatenate([np.asarray(hand).reshape(-1),np.asarray(board).reshape(-1)])

def key(rows):
    return hashlib.sha256(json.dumps([r['image'] for r in rows]).encode()).hexdigest()

def folder(name,rows):
    return BASE/(name+'-'+key(rows)[:16])

def cache(name):
    rows=rows_for(name)
    dest=folder(name,rows)
    dest.mkdir(exist_ok=True)
    start=time.monotonic()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i in range(0,len(rows),256):
            f=dest/f'{i:06}.npy'
            if f.exists():continue
            a=np.stack(list(pool.map(crop,[DATA/r['image'] for r in rows[i:i+256]])))
            tmp=f.with_suffix('.tmp')
            with tmp.open('wb') as fp:np.save(fp,a,allow_pickle=False)
            os.replace(tmp,f)
            print(name,i+len(a),len(rows),round(time.monotonic()-start,2),flush=True)
    atomic(dest/'complete.json',json.dumps(dict(key=key(rows),n=len(rows))))

if __name__=='__main__':
    for name in sys.argv[1:]:
        assert name in ('train','val','test','finish')
        cache(name)
