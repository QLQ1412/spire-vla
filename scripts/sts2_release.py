"""Build a reproducible, action-only candidate from frozen local manifests."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import io
import json
import math
import os
import zipfile

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/sts2-validation'
FROZEN = ROOT / 'outputs/sts2-unified'
OUT = ROOT / 'outputs/dataset-release/v1'
SPLITS = ('train', 'val', 'test')


def digest(b):
    return hashlib.sha256(b).hexdigest()


def line(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n'


def gesture(points):
    if len(points) != 32:
        raise ValueError('shape')
    for i, (u, v, b, dt) in enumerate(points):
        if not all(type(x) in (float, int) and math.isfinite(x) for x in (u, v, b, dt)):
            raise ValueError('number')
        if not (0 <= u <= 1 and 0 <= v <= 1 and b in (0, 1)):
            raise ValueError('coordinates')
        if not (0 < dt <= .25 if i else dt == 0):
            raise ValueError('timing')
    if not .25 <= sum(p[3] for p in points) <= 4:
        raise ValueError('duration')
    edges = [i for i in range(1,32) if points[i][2] != points[i-1][2]]
    if points[0][2] or len(edges) != 2 or edges[1] != 31:
        raise ValueError('buttons')
    a, b = (points[i] for i in edges)
    return 'drag' if math.hypot((a[0]-b[0])*1920, (a[1]-b[1])*1080) > 200 else 'click'


def inspect(item):
    row, meta = item
    if row['image'] != meta['image']:
        raise ValueError('Index mismatch')
    p = (DATA / row['image']).resolve()
    if not p.is_relative_to(DATA.resolve()) or p.suffix.lower() != '.png':
        raise ValueError('Unexpected source')
    if not p.is_file() or not p.with_suffix('.ack').is_file():
        return 'missing_receipt_or_frame', None
    if any(p.with_suffix(ext).exists() for ext in
           ('.internal', '.recovering', '.recovery', '.reject', '.invalid-frame')):
        return 'excluded_operation', None
    if not 0 <= meta['floor'] <= 17:
        return 'outside_act1', None
    if p.with_suffix('.helper').exists():
        return 'navigation_helper', None
    if (p.parent/'started').read_text().strip() != meta['seed']:
        raise ValueError('Seed mismatch')
    if int(p.with_suffix('.state').read_text(encoding='utf-8').split()[1]) != meta['floor']:
        raise ValueError('Floor mismatch')
    raw = p.read_bytes()
    sha = digest(raw)
    if sha != meta['sha256']:
        return 'hash_mismatch', None
    with Image.open(io.BytesIO(raw)) as im:
        if im.format != 'PNG' or im.size != (1920,1080):
            return 'viewport', None
        im.verify()
    try:
        kind = gesture(row['action'])
    except (TypeError,ValueError):
        return 'invalid_action', None
    return None, dict(frame_sha256=sha, kind=kind, action=row['action'],
                      group=digest(meta['seed'].encode())[:16])


def read_split(name, manifest):
    source = (FROZEN/f'act1-{name}.jsonl').read_bytes()
    if digest(source) != manifest[name]:
        raise ValueError('Frozen index changed')
    meta = (FROZEN/f'audit-{name}.jsonl').read_bytes()
    return list(zip(map(json.loads,source.splitlines()),map(json.loads,meta.splitlines()),strict=True))


def build():
    OUT.mkdir(parents=True,exist_ok=True)
    manifest = json.loads((FROZEN/'manifest.json').read_bytes())
    seen, groups = set(), set()
    stats, files, private = {}, {}, []
    for split in SPLITS:
        items = read_split(split,manifest)
        kinds, excluded = Counter(), Counter()
        rows, seeds = [], set()
        with ThreadPoolExecutor(3) as pool:
            for (src,_),(reason,rec) in zip(items,pool.map(inspect,items),strict=True):
                private.append(line(dict(split=split,image=src['image'],excluded=reason,
                                         sha256=rec['frame_sha256'] if rec else None)))
                if reason:
                    excluded[reason] += 1
                    continue
                if rec['frame_sha256'] in seen or rec['group'] in groups:
                    raise ValueError('Duplicate PNG or overlapping seed group')
                seen.add(rec['frame_sha256'])
                seeds.add(rec['group'])
                kinds[rec['kind']] += 1
                rows.append(line(rec))
        if not rows:
            raise ValueError('Empty split')
        groups.update(seeds)
        files[split+'.jsonl'] = ''.join(rows).encode()
        stats[split] = dict(source=len(items), kept=len(rows), groups=len(seeds), kinds=kinds,
                            excluded=excluded, sha256=digest(files[split+'.jsonl']))
        print(split,stats[split],flush=True)
    files['manifest.json'] = line(dict(schema=1,splits=stats)).encode()
    tmp = OUT/'actions.tmp'
    with zipfile.ZipFile(tmp,'w') as z:
        for name,data in files.items():
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            z.writestr(info,data,compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(tmp) as z:
        if set(z.namelist()) != set(files) or any(z.read(k) != v for k,v in files.items()):
            raise ValueError('Failed archive round trip')
    (OUT/'private-index.jsonl').write_bytes(''.join(private).encode())
    (OUT/'manifest.json').write_bytes(files['manifest.json'])
    dest = OUT/'actions-v1.zip'
    os.replace(tmp,dest)
    (OUT/'SHA256SUMS').write_bytes(f'{digest(dest.read_bytes())}  {dest.name}\n'.encode())
    print(dest,dest.stat().st_size)


if __name__ == '__main__':
    build()
