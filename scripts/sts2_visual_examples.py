"""Single training seed visual retrieval. No sequence number or live state as input."""
import json
import numpy as np
from PIL import Image
from pathlib import Path

BASE=Path(__file__).resolve().parents[1]
DATA=BASE/'data/sts2-validation'
TRAIN=BASE/'outputs/sts2-unified/expansion/train.jsonl'
SEED='2A2799E7DB2'


def feature(path):
    with Image.open(path) as im:
        rgb=np.asarray(im.convert('RGB').resize((160,90)),dtype=np.int16)
    return rgb[6:]


class Examples:
    def __init__(self):
        self.rows=[r for r in map(json.loads,TRAIN.read_bytes().splitlines()) if r['seed']==SEED]
        self.bank=np.stack([feature(DATA/r['image']) for r in self.rows])
        self.labels=[]
        for r in self.rows:
            a=r['action']
            press=next(v[:2] for v in a if v[2]>.5)
            self.labels.append(press+a[-1][:2])

    def match(self,path):
        delta=np.abs(self.bank-feature(path))
        def mean(y,z,x=0,w=160):
            return delta[:,y:z,x:w].mean((1,2,3))
        field=mean(4,63,10,150)
        hand=mean(69,84,37,123)
        button=mean(64,73,134,152)
        orb=mean(59,70,20,32)
        score=field+.75*hand+.35*button+.35*orb
        i=score.argmin()
        return i,score[i],field[i],hand[i],button[i],orb[i]
