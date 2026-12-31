"""Read the top-left HP fraction from the original screenshot in the assisted pilot."""
from pathlib import Path
import numpy as np
from PIL import Image
from sts2_visual_examples import DATA

BANK=Path(__file__).resolve().parents[1]/'outputs/sts2-film/hp-glyphs.npz'

def glyphs(path):
    with Image.open(path) as im:
        w,h=im.size
        box=tuple(round(n*s) for n,s in zip([175,17,306,64],[w/1920,h/1080]*2))
        a=np.asarray(im.crop(box).convert('RGB').resize((131,47)),dtype=np.int16)
    peak=a[:,:,0].max()
    if peak<40:return []
    mask=(a[:,:,0]>peak*.43)&(a[:,:,0]-a[:,:,1]>peak*.20)
    edges=np.flatnonzero(np.diff(np.r_[False,mask.any(0),False])).reshape(-1,2)
    out=[]
    for l,r in edges:
        g=mask[:,l:r]
        ys=np.flatnonzero(g.any(1))
        if len(ys)<16 or r-l<6:continue
        if r-l>19:return []
        tile=np.zeros((47,20),bool)
        left=(20-r+l)//2
        tile[:,left:left+r-l]=g
        out.append(tile)
    return out

def calibrate():
    banks={c:[] for c in '0123456789/'}
    for dr in sorted(DATA.glob('teacher-639333*')):
        seen=set()
        for p in sorted(dr.glob('*.state')):
            label=p.read_text().split()[3]
            if label in seen:continue
            seen.add(label)
            gs=glyphs(p.with_suffix('.png'))
            if len(gs)==len(label)+3:
                for c,g in zip(label+'/',gs):banks[c].append(g)
    if not all(banks.values()):raise ValueError('Incomplete HP glyphs')
    np.savez_compressed(BANK,**{'glyphs':np.stack([np.mean(v,axis=0)>.5 for v in banks.values()])})

def health(path):
    gs=glyphs(path)
    if len(gs) not in (4,5,6,7):return None
    with np.load(BANK,allow_pickle=False) as b:
        distances=(np.stack(gs)[:,None]!=b['glyphs']).sum((2,3))
    if distances.min(1).max()>72:return None
    s=''.join('0123456789/'[i] for i in distances.argmin(1))
    if s.count('/')!=1 or s[0]=='/' or s[-1]=='/':return None
    hp,cap=map(int,s.split('/'))
    return (hp,cap) if 0<hp<=cap<=999 else None

if __name__=='__main__':calibrate()
