"""Cache player HUD crops and auxiliary strategy targets only from the training split."""
from concurrent.futures import ThreadPoolExecutor
import json,os
from PIL import Image
import numpy as np
from sts2_ground_cache import BASE,DATA,key,rows_for,atomic
from sts2_hand_attention import validation_data
import torch

WORK=BASE/'tactics'
WORK.mkdir(exist_ok=True)


def hud(path):
    if not isinstance(path,Image.Image):
        with Image.open(path) as im:return hud(im)
    w,h=path.size
    # Left health/block and energy, at the same pixel scale as the hand.
    rect=(0,round(h*.55),round(w*.4),round(h*.95))
    return np.asarray(path.crop(rect).convert('RGB').resize((192,108),Image.Resampling.BILINEAR)).reshape(-1)


def truth(rows):
    from sts2_decision import decode,Table,Verb
    from spire.schema import SeatCol,IntentCol
    labels=[]
    for r in rows:
        p=DATA/r['image']
        v=json.loads(p.with_suffix('.decision').read_bytes())
        d=decode(v)
        if d.verb!='PLAY_CARD':raise ValueError('Invalid target')
        f=d.frame
        player=f.table(Table.SEATS)[0]
        energy=int(player[SeatCol.ENERGY])
        block=int(player[SeatCol.BLOCK])
        lines=p.with_suffix('.state').read_text().splitlines()
        if [energy,block]!=list(map(int,lines[0].split()[6:8])):raise ValueError('Player mismatch')
        incoming=sum(max(0,int(a[IntentCol.DMG_SEAT0]))*max(1,int(a[IntentCol.HITS])) for a in f.table(Table.INTENTS))
        hand=[int(s.split(':')[1]) for s in lines if s.startswith('hand:')]
        playable=np.full(10,-1,dtype=int)
        playable[:len(hand)]=0
        cards=f.table(Table.CARDS)
        for a in f.actions:
            if a[0]==Verb.PLAY_CARD:playable[hand.index(int(cards[a[3],2]))]=1
        level=lambda n:sum(int(n>k) for k in (0,5,10,16))
        labels.append([min(energy,4),level(block),level(incoming),level(incoming-block),*playable])
    return np.array(labels)


def cache(name,rows):
    folder=WORK/(name+'-'+key(rows)[:16])
    folder.mkdir(exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        for start in range(0,len(rows),256):
            p=folder/f'{start:06}.npy'
            if p.exists():continue
            x=np.stack(list(pool.map(hud,[DATA/r['image'] for r in rows[start:start+256]])))
            with p.with_suffix('.tmp').open('wb') as f:np.save(f,x,allow_pickle=False)
            os.replace(p.with_suffix('.tmp'),p)
            if start%1024==0:print(name,start,len(rows),flush=True)
    if name=='train':np.save(folder/'labels.npy',truth(rows))
    atomic(folder/'complete.json',json.dumps(dict(key=key(rows))))


def load(name,rows):
    folder=WORK/(name+'-'+key(rows)[:16])
    if json.loads((folder/'complete.json').read_bytes())['key']!=key(rows):raise ValueError('Cache mismatch')
    x=torch.from_numpy(np.concatenate([np.load(p) for p in sorted(folder.glob('[0-9]*.npy'))])).cuda()
    assert len(x)==len(rows)
    return x,torch.from_numpy(np.load(folder/'labels.npy')).long().cuda() if name=='train' else None


if __name__=='__main__':
    rows=rows_for('train')+rows_for('finish')
    cache('train',[rows[i] for i in torch.load(BASE/'attention/labels.pt',weights_only=True,map_location='cpu')['d']['ids'].tolist()])
    for name in ['val','test']:
        rows,_,mask,_=validation_data(name)
        cache(name,[r for r,take in zip(rows,mask) if take])
