"""Freeze the pilot validation seeds and check normalized action coordinates."""
import json,math
from collections import Counter
from sts2_mouse_queue import DATA,atomic
from PIL import Image
from sts2_act1_stats import reserved_seeds

VALID={'298F47EDC70','CF5ACB588EC','1EC1B612A4E'}

def pixels(u,v,width,height,left=0,top=0):
    if not (0<=u<=1 and 0<=v<=1 and width>0 and height>0):
        raise ValueError('invalid viewport or action')
    return (left+min(width-1,round(u*width)),top+min(height-1,round(v*height)))

def main():
    reserved=reserved_seeds()
    out={'train':[],'val':[]}
    seeds={k:set() for k in out}
    seen=set()
    sizes=Counter()
    for line in (DATA/'act1-flow.jsonl').read_text().splitlines():
        row=json.loads(line)
        image=DATA/row['image']
        assert image not in seen
        seen.add(image)
        seed=(image.parent/'started').read_text().strip()
        if seed in reserved:
            raise ValueError(f'Reserved independent test seed in training index: {seed}')
        split='val' if seed in VALID else 'train'
        seeds[split].add(seed)
        with Image.open(image) as im:
            w,h=im.size
        sizes[f'{w}x{h}']+=1
        action=row['action']
        assert len(action)==32 and [b for i,(_,_,b,_) in enumerate(action) if not i or b!=action[i-1][2]]==[0,1,0]
        for u,v,b,dt in action:
            assert math.isfinite(dt) and dt>=0
            pixels(u,v,w,h)
            for W,H in ((1280,720),(2560,1440)):
                x,y=pixels(u,v,W,H,123,87)
                assert abs(x-123-u*W)<=1 and abs(y-87-v*H)<=1
        out[split].append(line)
    assert seeds['val']==VALID and seeds['train'].isdisjoint(seeds['val'])
    report={'sizes':sizes}
    for k,lines in out.items():
        atomic(DATA/f'act1-{k}.jsonl','\n'.join(lines)+'\n')
        report[k]=dict(samples=len(lines),seeds=sorted(seeds[k]))
    atomic(DATA/'act1-split.json',json.dumps(report,indent=2))
    print(report)

if __name__=='__main__':main()
