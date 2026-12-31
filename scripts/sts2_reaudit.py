"""Materialize an independent v2 dataset. Never overwrite the pilot exports."""
from sts2_samples import boundaries
import json,collections
from sts2_decision import DATA
from sts2_mouse_audit import validate
from sts2_mouse_queue import atomic
from sts2_flow_data import sequence

def audit(d):
    spans=boundaries(d)
    files=sorted(d.glob('*.ack'),key=lambda p:int(p.with_suffix('.meta').read_text().split()[0]))
    old={json.loads(l)['image'] for l in (d/'flow.jsonl').read_bytes().splitlines()} if (d/'flow.jsonl').exists() else set()
    errors=collections.Counter()
    actions=collections.Counter()
    mouse=[]
    flow=[]
    for i,p in enumerate(files):
        try:
            row=validate(p,files[i+1] if i+1<len(files) else None,extended=True,spans=spans)
            action=sequence(row['events'])
        except (ValueError,KeyError,IndexError,OSError) as e:
            errors[str(e)]+=1
            continue
        actions[row['controls'][0].split(':')[0]]+=1
        mouse.append(row)
        flow.append(dict(image=row['image'],action=action))
    new={r['image'] for r in flow}
    recoveries=[]
    for marker in sorted(d.glob('*.recovering')):
        result=marker.with_suffix('.recovery')
        recoveries.append(dict(id=marker.stem,control=marker.read_text().strip(),
            outcome=result.read_text().strip() if result.exists() else 'pending'))
    report=dict(seed=(d/'started').read_text().strip(),recorded=len(files),accepted=len(flow),recoveries=recoveries,
                added=len(new-old),lost=sorted(old-new),actions=actions,excluded=errors)
    for name,rows in [('mouse',mouse),('flow',flow)]:
        atomic(d/(name+'-v2.jsonl'),''.join(json.dumps(r)+'\n' for r in rows))
    atomic(d/'audit-v2.json',json.dumps(report,indent=2))
    return report

def batch(refresh=True):
    plan=json.loads((DATA/'mouse-progress.json').read_text())
    dirs=[DATA/v['directory'] for v in plan['selected'].values()]
    stats={}
    for d in dirs:
        if not (d/'ended').exists():continue
        cached=d/'audit-v2.json'
        if refresh or not cached.exists() or cached.stat().st_mtime_ns<(d/'ended').stat().st_mtime_ns:
            stats[d.name]=audit(d)
        else:
            stats[d.name]=json.loads(cached.read_bytes())
    summary={k:sum(s[k] for s in stats.values()) for k in ('recorded','accepted','added')}
    summary['lost']=sum(len(s['lost']) for s in stats.values())
    summary['actions']=sum((collections.Counter(s['actions']) for s in stats.values()),collections.Counter())
    summary['natural']=sum((DATA/k/'ended').read_text().strip() in ('gameover','death')
                           and (DATA/k/'terminal.png').is_file() for k in stats)
    print(summary)
    atomic(DATA/'audit-v2.json',json.dumps(dict(summary=summary,runs=stats),indent=2))

def watch(plan):
    import time
    seeds=set(plan.read_text().split())
    start='teacher-'+plan.stem.split('-')[1]
    last={}
    idle=time.monotonic()
    while time.monotonic()-idle<180:
        try:
            runs=[d for d in DATA.glob('teacher-6*') if d.name>=start and (d/'started').exists()
                  and (d/'started').read_text().strip() in seeds]
            for d in runs:
                count=len(list(d.glob('*.ack')))
                done=(d/'ended').exists()
                if not done and count<last.get(d,0)+10:continue
                if last.get(d)==-1:continue
                print(d.name,audit(d),flush=True)
                last[d]=-1 if done else count
                idle=time.monotonic()
            if len(runs)==len(seeds) and all(last.get(d)==-1 for d in runs):break
        except (OSError,ValueError) as e:print('retry',repr(e),flush=True)
        time.sleep(5)
    time.sleep(8)
    batch(False)

if __name__=='__main__':
    import sys
    if len(sys.argv)==3 and sys.argv[1]=='--watch':watch(DATA/sys.argv[2])
    else:batch()
