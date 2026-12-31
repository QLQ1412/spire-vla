"""Build new training-only samples separately from frozen evaluation data."""
import json,hashlib
from collections import Counter
from pathlib import Path
from sts2_mouse_queue import DATA,atomic
from sts2_mouse_audit import validate
from sts2_samples import boundaries,capture_path
from sts2_flow_data import sequence
from sts2_navigation_supplement import candidates,clock
from sts2_mouse_infer import decode

BASE=DATA.parents[1]/'outputs/sts2-unified'
OUT=BASE/'expansion'
OUT.mkdir(exist_ok=True)
FIRST='teacher-639333666314358880'


def confirmed_rollin(previous,current,spans):
    """Require the student card to have left the hand in the same turn."""
    before=previous.with_suffix('.state').read_text().splitlines()
    after=current.with_suffix('.state').read_text().splitlines()
    b,a=before[0].split(),after[0].split()
    if b[1:3]!=a[1:3] or b[5]!=a[5]:return False
    start=previous.with_suffix('.state').stat().st_mtime_ns
    end=current.with_suffix('.state').stat().st_mtime_ns
    if any(start<=right and end>=left for left,right in spans):return False
    if previous.with_suffix('.invalid-frame').exists():return False
    def hand(lines):
        return [line.split()[0] for line in lines[1:] if line.startswith('hand:')]
    left=hand(before)
    op=previous.with_suffix('.cmd').read_text().split()[1]
    if op not in left:return False
    left.remove(op)
    return [k.split(':')[-1] for k in left]==[k.split(':')[-1] for k in hand(after)]


def build(d):
    spans=boundaries(d)
    acks=sorted(d.glob('*.ack'),key=clock)
    out={}
    student=set()
    for i,p in enumerate(acks):
        rec=json.loads(p.with_suffix('.execution').read_bytes())
        if rec['source']=='student_rollin':
            student.add(p.stem)
            continue
        if i+1==len(acks) and not (d/'ended').exists():continue
        try:
            row=validate(p,acks[i+1] if i+1<len(acks) else None,extended=True,draws=True,spans=spans)
            out[p.stem]=dict(action=sequence(row['events']),source='teacher_mouse')
        except (ValueError,KeyError,IndexError,OSError):pass
    for row in candidates(d,{capture_path(d/stem) for stem in out},Counter()):
        stem=Path(row['image']).stem
        if stem in student:raise ValueError('Student action in positive set')
        out[stem]=dict(action=row['action'],source=row['source'])
    for i,p in enumerate(acks):
        if p.stem not in out:continue
        r=out[p.stem]
        if 'rejected' in decode(r['action'],(0,0,1920,1080)):continue
        img=capture_path(p)
        if any(p.with_suffix(s).exists() for s in ('.internal','.recovery','.invalid-frame','.reject')):continue
        previous=acks[i-1] if i else None
        after_student=bool(previous and previous.stem in student and r['source']=='teacher_mouse'
                           and confirmed_rollin(previous,p,spans))
        yield dict(image=img.relative_to(DATA).as_posix(),sha256=hashlib.sha256(img.read_bytes()).hexdigest(),
                   after_student=after_student,**r)


def main():
    known=set()
    digests=set()
    for name in ('train','val','test'):
        for m in map(json.loads,(BASE/f'audit-{name}.jsonl').read_bytes().splitlines()):
            known.add(m['seed'])
            digests.add(m['sha256'])
    for batch in (DATA/'flow-pilot').glob('batch-*'):
        if (batch/'settings.json').exists() and json.loads((batch/'settings.json').read_bytes()).get('training_seed'):continue
        known.update(p.name for p in batch.iterdir() if p.is_dir())
    known.update(p.read_text().strip() for p in DATA.glob('teacher-6*/started') if p.parent.name<FIRST)
    rows=[]
    stats={}
    for d in sorted(DATA.glob('teacher-6*')):
        if d.name<FIRST or not (d/'started').exists():continue
        seed=(d/'started').read_text().strip()
        if seed in known:raise ValueError('Repeated or reserved seed '+seed)
        known.add(seed)
        closed=(d/'ended').exists()
        cache=OUT/(d.name+'.jsonl')
        if closed and cache.exists():
            accepted=list(map(json.loads,cache.read_bytes().splitlines()))
        else:
            accepted=[dict(seed=seed,**r) for r in build(d)]
            if closed:atomic(cache,''.join(json.dumps(r)+'\n' for r in accepted))
        stats[seed]=dict(closed=closed,accepted=len(accepted),after_student=sum(r['after_student'] for r in accepted),
                         recorded=len(list(d.glob('*.ack'))),queries=len(list(d.glob('*.rollin'))))
        if closed:rows.extend(accepted)
    duplicates=Counter(r['sha256'] for r in rows)
    rows=[r for r in rows if duplicates[r['sha256']]==1 and r['sha256'] not in digests]
    report=dict(seeds=stats,ready=len(rows),after_student=sum(r['after_student'] for r in rows))
    atomic(OUT/'train.jsonl',''.join(json.dumps(r)+'\n' for r in rows))
    atomic(OUT/'report.json',json.dumps(report,indent=2))
    print(report)


if __name__=='__main__':main()
