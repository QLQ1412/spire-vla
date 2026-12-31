"""Build an append-only supplement of audited teacher drags that draw more cards."""
from collections import Counter
import hashlib,json
from sts2_ground_cache import DATA,BASE,rows_for,atomic
from sts2_samples import boundaries
from sts2_mouse_audit import validate
from sts2_flow_data import sequence

WORK=BASE/'draw'
WORK.mkdir(exist_ok=True)


def build(split):
    rows=rows_for(split)
    if split=='train':rows+=rows_for('finish')
    seen={DATA/r['image'] for r in rows}
    dirs={p.parent for p in seen}
    previous=set()
    for d in dirs:
        for f in d.glob('*.png'):
            if f in seen:previous.add(f.stat().st_size)
    result=[]
    known=set()
    reject=Counter()
    for d in sorted(dirs):
        files=sorted(d.glob('*.ack'),key=lambda p:int(p.with_suffix('.meta').read_text().split()[0]))
        spans=boundaries(d)
        for p,q in zip(files,files[1:]):
            image=p.with_suffix('.png')
            if image in seen or not p.with_suffix('.decision').exists():continue
            cmd=p.with_suffix('.cmd').read_text().split()[1]
            if not cmd.startswith('hand:'):continue
            try:
                if not p.with_suffix('.execution').exists():raise ValueError('no receipt')
                h=lambda f:sum(s.startswith('hand:') for s in f.with_suffix('.state').read_text().splitlines())
                if h(q)<h(p):continue
                r=validate(p,q,extended=True,draws=True,spans=spans)
                action=sequence(r['events'])
                if image.stat().st_size in previous:raise ValueError('possible duplicate')
                digest=hashlib.sha256(image.read_bytes()).hexdigest()
                if digest in known:raise ValueError('duplicate')
                known.add(digest)
                result.append(dict(image=image.relative_to(DATA).as_posix(),action=action,card=cmd.split(':')[2]))
            except (OSError,ValueError,IndexError,KeyError) as e:reject[str(e)]+=1
    report=dict(count=len(result),seeds=len({r['image'].split('/')[0] for r in result}),
                cards=Counter(r['card'] for r in result),rejected=reject)
    atomic(WORK/f'{split}.jsonl',''.join(json.dumps(r)+'\n' for r in result))
    atomic(WORK/f'{split}.json',json.dumps(report,indent=2))
    print(split,report,flush=True)


if __name__=='__main__':
    for name in ['train','val','test']:build(name)
