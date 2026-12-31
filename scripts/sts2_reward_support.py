"""Screen-only support for rare full-inventory reward screens.

Slot appearance, row classes and candidate click centers come from verified
training screenshots. The UI flow still integrates the complete gesture.
"""
from functools import lru_cache
import json
import numpy as np
from sts2_ui_cache import UI,DATA,ui_rows,thumbnail,key

FILE=UI/'reward-support.npz'


def slots(image):
    return np.stack([image[2:9,x-3:x+3] for x in (71,79,88)]).astype(np.float32)


def label(image,row):
    y=(56,68)[row]
    return image[y-4:y+4,104:137].astype(np.float32)


@lru_cache(maxsize=1)
def bank():
    with np.load(FILE,allow_pickle=False) as f:
        return dict(f)


def distance(patches,x):
    return np.abs(patches-x).mean(axis=tuple(range(1,patches.ndim)))

def centered(x):
    # A hover lightens the button background while the icon and text remain.
    return x-.8*np.median(x,axis=(-3,-2),keepdims=True)

def tint(x):
    return (x[...,1]-x[...,0]).mean(axis=(-2,-1))


def alternative(image,candidate):
    # This branch only reconsiders a first-row reward click.
    b=bank()
    if np.linalg.norm((candidate-b['first'])*[1920,1080])>35:return None
    if (np.abs(slots(image)-b['empty']).mean(axis=(1,2,3))<b['threshold']).any():return None
    first=label(image,0)
    if tint(first)<b['min_tint']:return None
    scores=distance(b['rows'],centered(first))
    winners=scores.argsort()[:3]
    if scores[winners[0]]>b['limit'] or not b['potion'][winners].all():return None
    # Use the demonstrated second-row target only if the row is populated.
    second=label(image,1)
    available=distance(b['second_yes'],second).min()<distance(b['second_no'],second).min()
    return b['next'] if available else b['proceed']


def build():
    rows=ui_rows('train')
    folder=UI/('train-'+key(rows)[:16])
    all_slots=[]
    occupied=[]
    examples=[]
    potion=[]
    second=[[],[]]
    next_xy=[]
    first=[]
    proceed=[]
    for i,r in enumerate(rows):
        if i%256==0:pixels=np.load(folder/f'{i:06}.npy',mmap_mode='r')
        image=pixels[i%256]
        path=DATA/r['image']
        target=r['action'][-1][:2]
        cmd=path.with_suffix('.cmd').read_text().split()[1]
        if cmd.startswith('NProceedButton:'):proceed.append(target)
        if not cmd.startswith('reward:'):continue
        lines=path.with_suffix('.state').read_text().splitlines()
        if 'potions=' not in lines[0]:continue
        inventory=lines[0].split('potions=')[-1].split(',')
        if len(inventory)!=3:continue
        all_slots.append(slots(image))
        occupied.append([v!='-' for v in inventory])
        keys=[s.split()[0] for s in lines if s.startswith('reward:')]
        if not keys:continue
        if len(keys)>1 and keys[1]==cmd:next_xy.append(target)
        examples.append(label(image,0))
        potion.append(keys[0]=='reward:PotionReward')
        second[int(len(keys)>1)].append(label(image,1))
        if keys[0]==cmd:first.append(target)
    occupied=np.array(occupied)
    all_slots=np.stack(all_slots)
    empty=np.stack([np.median(all_slots[~occupied[:,i],i],axis=0) for i in range(3)])
    errors=np.abs(all_slots-empty).mean(axis=(2,3,4))
    threshold=(np.percentile(errors[~occupied],99)+np.percentile(errors[occupied],1))/2
    examples=np.stack(examples)
    min_tint=np.percentile(tint(examples[potion]),1)*.5
    examples=centered(examples)
    pos=examples[potion]
    limit=max(20.,np.percentile([np.sort(distance(pos,x))[2] for x in pos],99)*1.25)
    np.savez(FILE,empty=empty,threshold=threshold,limit=limit,min_tint=min_tint,rows=examples,potion=np.array(potion),
             second_yes=np.stack(second[1]),second_no=np.stack(second[0]),
             first=np.median(first,axis=0),next=np.median(next_xy,axis=0),proceed=np.median(proceed,axis=0))
    bank.cache_clear()
    print('references',len(examples),'potions',len(pos),'inventory accuracy',
          ((errors>=threshold)==occupied).mean(),'threshold',threshold,'limit',limit)


if __name__=='__main__':
    build()
    for name in ('train','val','test'):
        rows=ui_rows(name)
        folder=UI/(name+'-'+key(rows)[:16])
        used=good=0
        for i,r in enumerate(rows):
            if i%256==0:pixels=np.load(folder/f'{i:06}.npy',mmap_mode='r')
            alt=alternative(pixels[i%256],bank()['first'])
            if alt is None:continue
            used+=1
            state=(DATA/r['image']).with_suffix('.state').read_text().splitlines()
            good+=int('potions=' in state[0] and '-' not in state[0].split('potions=')[-1]
                      and any(s.startswith('reward:PotionReward ') for s in state))
        print(name,'matches',used,'full inventory with potion',good)
