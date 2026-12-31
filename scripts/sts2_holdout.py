"""Seal a prospective first-act test set. No training data are regenerated."""
import collections
import hashlib
import json
from pathlib import Path

from sts2_flow_eval import DATA, OUT, split
from sts2_mouse_queue import atomic
from sts2_mouse_audit import validate
from sts2_flow_data import sequence
from sts2_samples import boundaries


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scan(plan):
    runs = {}
    for folder in sorted(DATA.glob('teacher-6*')):
        if folder.name <= plan['after'] or not (folder/'started').is_file():
            continue
        seed = (folder/'started').read_text().strip()
        if seed not in plan['seeds']:
            continue
        if seed in runs:
            raise ValueError('Multiple attempts for reserved seed ' + seed)
        runs[seed] = folder
    return runs


def seal():
    plan = json.loads((OUT/'holdout-plan.json').read_bytes())
    if plan['frozen'] != json.loads((OUT/'manifest.json').read_bytes()):
        raise ValueError('Original split manifest changed')
    runs = scan(plan)
    pending = [s for s in plan['seeds'] if s not in runs or not (runs[s]/'ended').exists()]
    if pending:
        raise SystemExit(f'Waiting for {len(pending)} of {len(plan["seeds"])} runs')
    originals = [DATA/r['image'] for k in ('train', 'val') for r in split(k)]
    seeds = {(d/'started').read_text().strip() for d in {p.parent for p in originals}}
    if seeds.intersection(plan['seeds']):
        raise ValueError('Seed leakage')
    known = {sha(p) for p in originals}
    output, summary = [], {}
    for seed in plan['seeds']:
        d = runs[seed]
        if (d/'protocol').read_text().strip() != 'mouse-v2':
            raise ValueError('Missing mouse-v2 provenance')
        spans = boundaries(d)
        files = sorted(d.glob('*.ack'),key=lambda f:int(f.with_suffix('.meta').read_text().split()[0]))
        counts, reasons = collections.Counter(), collections.Counter()
        for i, file in enumerate(files):
            try:
                row = validate(file,files[i+1] if i+1<len(files) else None,extended=True,spans=spans)
                action = sequence(row['events'])
            except (ValueError,KeyError,IndexError,OSError) as e:
                reasons[str(e)] += 1
                continue
            lines = file.with_suffix('.state').read_text().splitlines()
            floor = int(lines[0].split()[1])
            if floor>17 or (floor==17 and row['controls'][0].startswith('map:')):
                reasons['outside first act'] += 1
                continue
            image = d/row['image']
            digest = sha(image)
            if digest in known:
                reasons['duplicate PNG'] += 1
                continue
            known.add(digest)
            output.append(dict(image=image.relative_to(DATA).as_posix(),action=action))
            counts['accepted'] += 1
            if floor>=12:
                counts['late'] += 1
            if floor==17 and any(s.startswith('enemy:') for s in lines):
                counts['boss'] += 1
        summary[seed] = dict(directory=d.name,result=(d/'ended').read_text().strip(),
                             recorded=len(files),counts=counts,excluded=reasons)
    if not output:
        raise ValueError('Empty test set')
    target = OUT/'holdout.jsonl'
    raw = ''.join(json.dumps(r)+'\n' for r in output).encode()
    if target.exists() and target.read_bytes()!=raw:
        raise ValueError('Refusing to overwrite a different holdout')
    if not target.exists():
        temp = target.with_suffix('.tmp')
        temp.write_bytes(raw)
        temp.replace(target)
    report = dict(sha256=sha(target),samples=len(output),runs=summary)
    atomic(OUT/'holdout-report.json',json.dumps(report,indent=2))
    print(len(output), 'samples,',sum(s['counts']['boss'] for s in summary.values()),'boss actions')


if __name__ == '__main__':
    seal()
