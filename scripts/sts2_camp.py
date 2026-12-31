"""Optional screenshot-based camp heuristic. Does not use saves or controls at inference."""
from functools import lru_cache
import json
from PIL import Image
import numpy as np
from sts2_ui_cache import DATA,UI,ui_rows,thumbnail,key
from sts2_ground_cache import rows_for

FILE=UI/'camp.npz'


def unit(x):
    z=x.astype('f').flatten()
    z-=z.mean()
    return z/max(1.,np.linalg.norm(z))


def bed(rgb):
    return unit(rgb[36:55,91:119])


def hp(image):
    w,h=image.size
    crop=image.crop((round(174*w/1920),round(18*h/1080),round(267*w/1920),round(59*h/1080)))
    return unit(np.array(crop.convert('RGB').resize((76,34),Image.Resampling.BILINEAR))[:,:,0])


def build():
    from sts2_decision import decode,Table
    from spire.schema import SeatCol
    templates={}
    for r in rows_for('train'):
        p=DATA/r['image']
        if not p.with_suffix('.decision').exists():continue
        a=decode(json.loads(p.with_suffix('.decision').read_bytes())).frame.table(Table.SEATS)[0]
        pair=int(a[SeatCol.HP]),int(a[SeatCol.MAX_HP])
        if pair not in templates:
            with Image.open(p) as im:templates[pair]=hp(im)
    beds=[]
    centers=[]
    for r in ui_rows('train'):
        if abs(r['action'][-1][1]*1080-336)>3:continue
        p=DATA/r['image']
        if not p.with_suffix('.cmd').read_text().split()[1].startswith('NRestSiteButton:'):continue
        buttons=[line.split()[1:] for line in p.with_suffix('.state').read_text().splitlines() if line.startswith('NRestSiteButton:')]
        if len(buttons)!=2:continue
        centers.append(np.array(buttons[0],dtype='f')/[1920,1080])
        beds.append(bed(thumbnail(p)))
    if len(beds)<2 or not np.allclose(centers,centers[0]):raise ValueError('Insufficient bed references')
    np.savez(FILE,refs=np.stack(list(templates.values())),values=np.array(list(templates)),
             bed=unit(np.median(beds,axis=0)),target=np.array(centers[0],dtype='f'))
    bank.cache_clear()


@lru_cache(maxsize=1)
def bank():
    with np.load(FILE,allow_pickle=False) as f:return dict(f)


def decision(rgb,image):
    b=bank()
    if bed(rgb)@b['bed']<.94:return None
    scores=b['refs']@hp(image)
    i=int(scores.argmax())
    current,maximum=map(int,b['values'][i])
    # Rest unless a close template match shows less than 30% health missing.
    heal=scores[i]<.90 or current<=.70*maximum
    return current,maximum,float(scores[i]),heal


def match(rgb,image,candidate):
    # The bed remains visible after a choice. Only reconsider a smith click.
    if np.linalg.norm(candidate*[1920,1080]-[1133,336])>50:return None
    d=decision(rgb,image)
    return bank()['target'].copy() if d and d[3] else None


def check():
    b=bank()
    for name in ('train','val','test'):
        rows=ui_rows(name)
        folder=UI/(name+'-'+key(rows)[:16])
        found=[]
        for i,r in enumerate(rows):
            if i%256==0:images=np.load(folder/f'{i:06}.npy',mmap_mode='r')
            if bed(images[i%256])@b['bed']<.94:continue
            p=DATA/r['image']
            with Image.open(p) as im:
                found.append((p.with_suffix('.state').read_text().split()[2:4],decision(images[i%256],im)))
        print(name,len(found),found[:6],flush=True)


if __name__=='__main__':
    build()
    check()
