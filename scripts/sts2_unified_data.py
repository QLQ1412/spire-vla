"""Build a seed-disjoint unified screenshot/gesture benchmark. No game control metadata in model inputs."""
import hashlib,json,os
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image
import numpy as np
from sts2_ground_cache import DATA,BASE,rows_for,atomic
from sts2_flow_eval import seeds
from sts2_mouse_infer import decode

ROOT=BASE.parent/'sts2-unified'
ROOT.mkdir(exist_ok=True)
SUP=BASE.parent/'sts2-supplement/visible'


def inputs(name):
    rows=rows_for(name)
    families=[('core',rows)]
    if name!='test':
        families.append(('supplement',list(map(json.loads,(SUP/f'act1-{name}.jsonl').read_bytes().splitlines()))))
    families.append(('draw',list(map(json.loads,(BASE/'draw'/f'{name}.jsonl').read_bytes().splitlines()))))
    for family,group in families:
        for r in group:
            yield family,dict(image=r['image'],action=r['action'])


def audit(item):
    family,r=item
    p=DATA/r['image']
    if p.with_suffix('.invalid-frame').exists() or p.with_suffix('.internal').exists():
        return 'non_mouse_or_missing_frame',None
    if not p.with_suffix('.ack').is_file():return 'no_ack',None
    a=decode(r['action'],[0,0,1920,1080])
    if 'rejected' in a:return a['rejected'],None
    with Image.open(p) as im:
        if im.size!=(1920,1080):return 'viewport',None
        im.verify()
    sha=hashlib.sha256(p.read_bytes()).hexdigest()
    down,up=[e for e in a['events'] if e['kind']!='move']
    drag=np.hypot(up['x']-down['x'],up['y']-down['y'])>200
    return None,dict(source=family,image=r['image'],sha256=sha,kind='drag' if drag else 'click',
                     seed=(p.parent/'started').read_text().strip(),floor=int(p.with_suffix('.state').read_text().split()[1]))


def build():
    groups={n:list(inputs(n)) for n in ('train','val','test')}
    ids={n:seeds([r for _,r in a]) for n,a in groups.items()}
    if sum(map(len,ids.values()))!=len(set.union(*ids.values())):raise ValueError('Overlapping seeds')
    seen=defaultdict(list)
    exclusions=defaultdict(Counter)
    entries=defaultdict(list)
    for name,items in groups.items():
        with ThreadPoolExecutor(4) as pool:
            for (_,row),(error,info) in zip(items,pool.map(audit,items),strict=True):
                if error:
                    exclusions[name][error]+=1
                    continue
                seen[info['sha256']].append(name)
                entries[name].append((row,info))
        print(name,'checked',len(items),dict(exclusions[name]),flush=True)
    report={}
    manifest={}
    for name in groups:
        usable=[]
        meta=[]
        for r,m in entries[name]:
            if len(seen[m['sha256']])>1:
                exclusions[name]['duplicate_png']+=1
                continue
            usable.append(r)
            meta.append(m)
        content=''.join(json.dumps(r,allow_nan=False,separators=(',',':'))+'\n' for r in usable)
        dst=ROOT/f'act1-{name}.jsonl'
        digest=hashlib.sha256(content.encode()).hexdigest()
        if dst.exists() and hashlib.sha256(dst.read_bytes()).hexdigest()!=digest:
            raise ValueError('Snapshot is frozen. Use a new output directory.')
        if not dst.exists():
            tmp=dst.with_suffix('.tmp')
            tmp.write_bytes(content.encode())
            os.replace(tmp,dst)
        manifest[name]=digest
        atomic(ROOT/f'audit-{name}.jsonl',''.join(json.dumps(m)+'\n' for m in meta))
        report[name]=dict(n=len(usable),seeds=len(set(a['seed'] for a in meta)),source=Counter(a['source'] for a in meta),
                          gesture=Counter(a['kind'] for a in meta),floors=Counter(a['floor'] for a in meta),excluded=exclusions[name])
        print(name,report[name]['n'],report[name]['seeds'],report[name]['gesture'],report[name]['excluded'],flush=True)
    atomic(ROOT/'manifest.json',json.dumps(manifest,indent=2))
    atomic(ROOT/'report.json',json.dumps(report,indent=2))


if __name__=='__main__':build()
