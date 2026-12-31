"""Watch verified first-act samples and launch a single frozen-split training epoch."""
import hashlib,json,msvcrt,os,shutil,subprocess,sys,time
from pathlib import Path
import sts2_act1_stats as stats
import sts2_act1_split as split
from sts2_mouse_queue import atomic,DATA

ROOT=DATA.parents[1]
OUT=ROOT/'outputs/sts2-act1-epoch1'
MINIMUM={'training':10000,'late':500,'boss':100,'boss_seeds':5}
STATUS=DATA/'act1-pipeline.json'

def status(stage,**values):
    record=dict(stage=stage,updated=time.strftime('%Y-%m-%d %H:%M:%S'),minimum=MINIMUM,**values)
    atomic(STATUS,json.dumps(record,indent=2))
    print(record,flush=True)

def coverage():
    tally=dict(training=0,late=0,boss=0,boss_seeds=0,validation=0)
    cache={}
    for line in (DATA/'act1-flow.jsonl').read_bytes().splitlines():
        path=DATA/json.loads(line)['image']
        d=path.parent
        if d not in cache:cache[d]=[(d/'started').read_text().strip(),0]
        if cache[d][0] in split.VALID:
            tally['validation']+=1
            continue
        tally['training']+=1
        lines=path.with_suffix('.state').read_text().splitlines()
        floor=int(lines[0].split()[1])
        if floor>=12:tally['late']+=1
        if floor==17 and any(l.startswith('enemy:') for l in lines):
            tally['boss']+=1
            cache[d][1]+=1
    tally['boss_seeds']=len({s for s,n in cache.values() if n})
    return tally

def ready(counts):
    return all(counts[k]>=v for k,v in MINIMUM.items())

def copy_split(name,expected):
    target=OUT/name
    tmp=target.with_suffix('.jsonl.tmp')
    shutil.copyfile(DATA/name,tmp)
    if hashlib.sha256(tmp.read_bytes()).hexdigest()!=expected:
        raise ValueError(f'Split changed during copy: {name}')
    os.replace(tmp,target)

def freeze():
    split.main()
    OUT.mkdir(exist_ok=True,parents=True)
    hashes={}
    for key in ('train','val'):
        name=f'act1-{key}.jsonl'
        data=(DATA/name).read_bytes()
        hashes[key]=hashlib.sha256(data).hexdigest()
        copy_split(name,hashes[key])
    atomic(OUT/'manifest.json',json.dumps(hashes,indent=2))

def main():
    lock=(DATA/'act1-pipeline.lock').open('a+b')
    lock.seek(0)
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    if (OUT/'done.json').exists():return
    check='--check' in sys.argv
    previous=None
    while check or not (OUT/'manifest.json').exists():
        try:
            if (DATA/'act1.pause').exists():
                status('paused')
                return
            stamp=(DATA/'mouse-progress.json').stat().st_mtime_ns
            if stamp!=previous:
                stats.main()
                counts=coverage()
                status('collecting',counts=counts)
                previous=stamp
                if check:return
                if ready(counts):
                    status('freezing',counts=counts)
                    # Freeze while the collector still owns its own independent output files.
                    freeze()
                    break
            if shutil.disk_usage(DATA).free<15_000_000_000:
                atomic(DATA/'teacher.stop','storage limit')
                status('storage limit')
                return
        except (OSError,KeyError,ValueError,AssertionError) as exc:
            if check:raise
            print('retry indexing',repr(exc),flush=True)
            previous=None
        time.sleep(60)
    if (DATA/'act1.pause').exists():return
    atomic(DATA/'teacher.stop','first act target reached')
    for _ in range(60):
        if not (DATA/'teacher.active').exists():break
        time.sleep(1)
    status('training',epochs=1)
    with (OUT/'training.log').open('a',encoding='utf8') as log:
        rc=subprocess.call([sys.executable,'-u',str(ROOT/'scripts/sts2_flow_train.py')],cwd=ROOT,
                           stdout=log,stderr=subprocess.STDOUT)
    status('complete' if rc==0 and (OUT/'done.json').exists() else 'training failed',returncode=rc)

if __name__=='__main__':main()
