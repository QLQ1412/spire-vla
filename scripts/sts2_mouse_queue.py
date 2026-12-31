"""Rebuild the batch checkpoint from append-only per-attempt directories."""
import json, sys, os
from pathlib import Path

DATA = Path(__file__).resolve().parents[1]/'data/sts2-validation'

def atomic(path, content):
    temp = path.with_name(path.name+f'.{os.getpid()}.tmp')
    temp.write_text(content, encoding='utf8')
    temp.replace(path)

def checkpoint(root=DATA, repair=False,act1=None):
    if act1 is None:act1=(root/'teacher.act1').exists()
    plan = root/'mouse-plan.json'
    if not plan.exists():
        seeds = (root/'plan-639331805080227494.txt').read_text().split()
        if len(set(seeds)) != 100 or len(seeds)!=100 or not all(s.isalnum() for s in seeds):
            raise ValueError('invalid seed plan')
        atomic(plan,json.dumps(dict(seeds=seeds[1:]+seeds[:1],
                                    after=max(d.name for d in root.glob('teacher-6*'))),indent=2))
    config=json.loads(plan.read_text())
    seeds=list(config['seeds'])
    extension=root/'act1-additional-seeds.json'
    if act1 and extension.exists():
        seeds.extend(json.loads(extension.read_bytes())['seeds'])
        if len(seeds)!=len(set(seeds)) or any(not s.isascii() or not s.isalnum() or not 4<=len(s)<=20 for s in seeds):
            raise ValueError('Invalid additional seeds')
    best={}
    latest={}
    for d in sorted(root.glob('teacher-6*')):
        if d.name<=config['after'] or not (d/'started').exists():continue
        seed=(d/'started').read_text().strip()
        if seed not in seeds:continue
        result=(d/'ended').read_text().strip() if (d/'ended').exists() else 'open'
        done=result in ('death','gameover') and (d/'terminal.png').is_file() and (d/'terminal.png').stat().st_size>0
        floor=d/'act1.floor'
        evidence=d/'act1-complete.png'
        if act1 and result=='act1_complete' and floor.exists() and evidence.exists():
            number=floor.read_text().strip()
            done=number.isdecimal() and int(number)>=18 and evidence.stat().st_size>0
        flow=d/'flow.jsonl'
        if repair and (not flow.exists() or any(f.stat().st_mtime_ns>flow.stat().st_mtime_ns for f in d.glob('*.ack'))):
            import contextlib
            from sts2_mouse_audit import export
            with contextlib.redirect_stdout(sys.stderr):export(d)
        count=sum(1 for _ in flow.open('rb')) if flow.exists() else 0
        latest[seed]=result
        row=dict(directory=d.name,complete=done,result=result,samples=count)
        if seed not in best or (done,count)>=(best[seed]['complete'],best[seed]['samples']):
            best[seed]=row
    pending=[s for s in seeds if s not in best or not best[s]['complete']]
    pending.sort(key=lambda s:0 if latest.get(s) in ('open','stop') else 1 if s not in latest else 2)
    report=dict(scope='act1' if act1 else 'full',total=len(seeds),completed=len(seeds)-len(pending),
                act1_clears=sum(r['complete'] and r['result']=='act1_complete' for r in best.values()),
                samples=sum(r['samples'] for r in best.values()),
                pending=pending,selected=best)
    atomic(root/'mouse-progress.json',json.dumps(report,indent=2))
    return report

if __name__=='__main__':
    prepare='--prepare' in sys.argv
    state=checkpoint(repair=prepare and '--no-repair' not in sys.argv,
                     act1=True if '--act1' in sys.argv else False if '--full' in sys.argv else None)
    if prepare:
        used=set()
        if '--fresh' in sys.argv:
            used={p.read_text().strip() for p in DATA.glob('teacher-*/started')}
            used.update(p.name for p in (DATA/'flow-pilot').glob('batch-*/*') if p.is_dir())
        for seed in state['pending']:
            if '--fresh' not in sys.argv or seed not in state['selected'] and seed not in used:print(seed)
    else:print({k:state[k] for k in ('total','completed','samples')})
