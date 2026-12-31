"""Visual guard for predicted end-turn gestures during the opponent animation."""
import functools,json
from pathlib import Path
import numpy as np
from PIL import Image
from sts2_ground_cache import BASE,DATA,rows_for

REFERENCE=BASE/'turn-reference.npz'


def patch(path):
    with Image.open(path) as im:
        w,h=im.size
        rect=(round(w*.838),round(h*.78),round(w*.948),round(h*.872))
        return np.array(im.crop(rect).convert('RGB').resize((40,20),Image.Resampling.BILINEAR),dtype=np.float32)


@functools.lru_cache(maxsize=1)
def reference():
    with np.load(REFERENCE,allow_pickle=False) as bank:
        return bank['rgb'],float(bank['threshold'])


def wait_needed(path,answer):
    down=next((e for e in answer['events'] if e['kind']=='down'),None)
    if down is None:return False
    _,_,w,h=answer['viewport']
    x,y=down['x']/w,down['y']/h
    if not (.836<x<.953 and .784<y<.88):return False
    rgb,threshold=reference()
    return bool(np.mean(abs(patch(path)-rgb))>threshold)


def train():
    examples=[]
    for r in rows_for('train'):
        a=r['action'][-1]
        if .88<a[0]<.91 and .81<a[1]<.84:
            examples.append(patch(DATA/r['image']))
            if len(examples)==192:break
    bank=np.stack(examples)
    rgb=np.median(bank,axis=0)
    errors=np.mean(abs(bank-rgb),axis=(1,2,3))
    threshold=max(18.,float(np.percentile(errors,99.5))*2)
    print('Training references',len(bank),'mean error',np.mean(errors),'threshold',threshold)
    np.savez(REFERENCE,rgb=rgb,threshold=threshold)
    reference.cache_clear()


def check():
    from collections import Counter
    for batch in sorted((DATA/'flow-pilot').glob('batch-*')):
        counts=Counter()
        for p in batch.glob('*/*.ack'):
            answer=json.loads(p.with_suffix('.json').read_bytes())
            down=next(e for e in answer['events'] if e['kind']=='down')
            if not (1605<down['x']<1830 and 847<down['y']<950):continue
            present='NEndTurnButton:' in p.with_suffix('.state').read_text()
            hold=wait_needed(p.with_suffix('.png'),answer)
            counts[('visible' if present else 'absent')+('_wait' if hold else '_send')]+=1
        print(batch.name,counts)


if __name__=='__main__':
    train()
    check()
