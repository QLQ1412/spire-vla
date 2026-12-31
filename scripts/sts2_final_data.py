"""Audit the original frozen splits and three additional teacher runs."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib,json
from sts2_unified_cache import DATA,ROOT,read
from sts2_mouse_infer import decode
from sts2_mouse_queue import atomic

OUT=ROOT/'act1-final'
EXTRA=ROOT/'expansion/train.jsonl'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def inspect(pair):
    row,info=pair
    p=DATA/row['image']
    if row['image']!=info['image']:return 'order'
    if not p.is_file():return 'missing'
    if not p.with_suffix('.ack').is_file():return 'missing_ack'
    if p.with_suffix('.internal').exists() or p.with_suffix('.invalid-frame').exists():return 'internal'
    if (p.parent/'started').read_text().strip()!=info['seed']:return 'seed'
    if sha(p)!=info['sha256']:return 'hash'
    if 'rejected' in decode(row['action'],(0,0,1920,1080)):return 'invalid_mouse'
    return 'valid'

def audit():
    OUT.mkdir(exist_ok=True)
    report={}
    seeds=set()
    hashes=set()
    with ThreadPoolExecutor(5) as pool:
        for split in ['train','val','test','expansion']:
            if split=='expansion':
                rows=meta=list(map(json.loads,EXTRA.read_bytes().splitlines()))
            else:
                rows=read(split)
                meta=list(map(json.loads,(ROOT/f'audit-{split}.jsonl').read_bytes().splitlines()))
            ids={m['seed'] for m in meta}
            unique={m['sha256'] for m in meta}
            reasons=list(pool.map(inspect,zip(rows,meta,strict=True)))
            report[split]=dict(n=len(rows),seeds=len(ids),duplicate=len(rows)-len(unique),
                overlaps=len(hashes&unique),shared_seeds=sorted(ids&seeds),counts=Counter(reasons),
                invalid=[i for i,r in enumerate(reasons) if r!='valid'])
            seeds.update(ids)
            hashes.update(unique)
            print(split,{k:v for k,v in report[split].items() if k!='invalid'},flush=True)
    report.update(manifest=sha(ROOT/'manifest.json'),expansion_hash=sha(EXTRA))
    atomic(OUT/'audit.json',json.dumps(report,indent=2))

if __name__=='__main__':
    audit()
