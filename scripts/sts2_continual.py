"""Alternating first-act trials with offline mixed replay. Run from project root."""
import json
import msvcrt
import os
import re
import shutil
import time
import uuid
from pathlib import Path
from sts2_selfplay_loop import BASE,PILOTS,OUT,PYTHON,play,result,write,digest,run,export_success
from sts2_selfplay_storage import batch_dir,size,remove_failed_video

ROOT=OUT/'continuous-v1'
JOURNAL=ROOT/'journal.json'
FROZEN=BASE/'outputs/sts2-unified/act1-final'
SEEDS=('AAEE3592132','D13B67C1AF1')
FIT=BASE/'scripts/sts2_replay_fit.py'
FAIL={'unchanged','limit','gameover','visual_timeout','rejected'}

def read(path):
    return json.loads(path.read_bytes())

def save(s):
    write(JOURNAL,s)

def initialize():
    model=FROZEN/'final.pt'
    info=read(FROZEN/'final.json')
    if digest(model)!=info['sha256'] or digest(FROZEN/'audit.json')!=info['audit']:
        raise RuntimeError('Frozen baseline or dataset audit changed')
    if JOURNAL.exists():
        s=read(JOURNAL)
        if s['schema']!=2 or s['run_dir']!=str(ROOT) or s['base']!=info['sha256']:
            raise RuntimeError('Unexpected run journal')
        return s
    return dict(schema=2,run_dir=str(ROOT),base=info['sha256'],token=uuid.uuid4().hex,
                counter=0,seed=SEEDS[0],active=None,trial=None,phase='play',games=[],
                models={k:dict(checkpoint=str(model),checkpoint_sha256=info['sha256']) for k in SEEDS},
                totals={k:dict(played=0,won=0,promoted=0,best=0) for k in SEEDS},
                videos={},owned=[],fits=[])

def check_batch(s,g):
    name=g['batch']
    if not re.fullmatch(r'batch-\d+',name):raise ValueError(name)
    d=batch_dir(name)
    k=g['seed']
    if d!=PILOTS/name or k not in SEEDS or (d/k).resolve()!=d/k or (d/k).is_symlink():
        raise ValueError('Invalid trial path')
    cfg=read(d/'settings.json')
    if (cfg.get('run_token')!=s['token'] or cfg['seeds']!=[k] or cfg['weights']!=g['checkpoint_sha256']
        or cfg['model']!='night_loop' or not cfg['local_pid'] or not (d/'done').is_file()
        or not (d/k/'ended').is_file() or (d/'error.log').exists()
        or [p.name for p in d.iterdir() if p.is_dir()]!=[k]):
        raise RuntimeError(f'Unverified trial {name}')
    return d

def cleanup(s):
    # Only retire completed batches stamped by this run. Protect two seeds independently.
    keep=set()
    for k in SEEDS:
        for won,count in ((False,3),(True,1)):
            keep.update([g['batch'] for g in s['owned'] if g['seed']==k and g['success']==won][-count:])
    for g in s['owned'][:]:
        if g['batch'] in keep:continue
        if batch_dir(g['batch']).exists():
            d=check_batch(s,g)
            if g['success'] and g['seed'] not in s['videos']:continue
            shutil.rmtree(d)
        s['owned'].remove(g)
        save(s)
    protected={Path(m['checkpoint']).parent for m in s['models'].values()}
    if s['trial']:protected.add(Path(s['trial']['checkpoint']).parent)
    for d in ROOT.glob('fit-*'):
        if not re.fullmatch(r'fit-\d+',d.name) or d in protected or d.resolve()!=d or d.is_symlink():continue
        if int(d.name[4:])<=s['counter']-6 and (d/'result.json').is_file():
            r=read(d/'result.json')
            if r.get('run_token')==s['token']:shutil.rmtree(d)
    for log in ROOT.glob('game-*.log'):
        if re.fullmatch(r'game-\d+\.log',log.name) and int(log.stem[5:])<=s['counter']-16:
            log.unlink()
    used=size(ROOT)+sum(size(batch_dir(g['batch'])) for g in s['owned'])
    s['rolling_bytes']=used
    if shutil.disk_usage(ROOT).free<20_000_000_000 or used>12_000_000_000:
        raise RuntimeError('Storage threshold reached, paused before next game')

def rotate(s):
    s.update(seed=SEEDS[(SEEDS.index(s['seed'])+1)%len(SEEDS)],phase='play',trial=None)

def finish(s,folder):
    k=s['seed']
    g=dict(batch=folder.name,seed=k,checkpoint=s['checkpoint'],checkpoint_sha256=s['checkpoint_sha256'])
    d=check_batch(s,g)
    g.update(result(d,k))
    if not g['success'] and (g['outcome'] not in FAIL or g['actions']==0):
        raise RuntimeError(f'Interrupted trial {g}')
    stats=s['totals'][k]
    stats['played']+=1
    stats['won']+=int(g['success'])
    stats['best']=max(stats['best'],g['floor'])
    trial=s['trial']
    if trial:
        g['against']=trial['baseline']
        g['promoted']=g['success'] or g['floor']>max(trial['floor'],s['models'][k].get('floor',0))
        if g['promoted']:
            s['models'][k]={key:g[key] for key in ('checkpoint','checkpoint_sha256','floor')}
            stats['promoted']+=1
    else:
        s['models'][k]['floor']=max(s['models'][k].get('floor',0),g['floor'])
    s['active']=None
    s['counter']+=1
    s['games']=(s['games']+[g])[-32:]
    s['owned'].append(g)
    s['phase']='post'
    save(s)
    print('completed',k,g,flush=True)

def post(s):
    g=s['games'][-1]
    k=s['seed']
    d=check_batch(s,g)
    if g['success']:
        if k not in s['videos']:
            export_success(s)
            if not s.get('video'):raise RuntimeError(s['video_error'])
            s['videos'][k]=s.pop('video')
        rotate(s)
    else:
        remove_failed_video(d,k,apply=True)
        if s['trial']:rotate(s)
        else:s['phase']='fit'
    save(s)

def train(s):
    k=s['seed']
    last=s['games'][-1]
    d=check_batch(s,last)
    out=ROOT/f"fit-{s['counter']:06d}"
    out.mkdir(exist_ok=True)
    report=out/'result.json'
    if not report.exists():
        cmd=[PYTHON,'-u',FIT,'--batch',d,'--seed',k,'--start',last['checkpoint'],'--out',out]
        for g in [a for a in s['owned'] if a['seed']==k and not a['success'] and a['batch']!=d.name][-2:]:
            cmd.extend(['--replay-batch',check_batch(s,g)])
        if run(cmd,out/'train.log'):raise RuntimeError(f'Failed fit, see {out}')
    r=read(report)
    if (r['batch']!=d.name or r['seed']!=k or r['start_sha256']!=last['checkpoint_sha256']
        or r.get('run_token',s['token'])!=s['token']):raise ValueError('Fit mismatch')
    write(report,r|dict(run_token=s['token']))
    summary={key:r[key] for key in ('seed','batch','aligned','aligned_on_floor','selected','rng')}
    if r['selected'] is not None:
        p=out/'candidate.pt'
        if digest(p)!=r['candidate_sha256']:raise ValueError('Candidate changed')
        metrics=next(m for m in r['history'] if m['step']==r['selected'])
        summary['hits']={a:m['hit'] for a,m in metrics.items() if a!='step'}
        s['trial']=dict(checkpoint=str(p),checkpoint_sha256=digest(p),floor=last['floor'],baseline=d.name)
        s['phase']='play'
    else:rotate(s)
    s['fits']=(s['fits']+[summary])[-32:]
    save(s)
    print('fit',summary,flush=True)

def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'driver.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        s=initialize()
        os.environ['STS2_SELFPLAY_TOKEN']=s['token']
        s['pid']=os.getpid()
        s.pop('error',None)
        save(s)
        try:
            while True:
                if s['active']:
                    new=[p for p in PILOTS.glob('batch-*') if p.name not in s['active']['before']
                         and (p/'settings.json').exists() and read(p/'settings.json').get('run_token')==s['token']]
                    if len(new)!=1:raise RuntimeError('Unresolved game in journal, inspect pilot before resuming')
                    finish(s,new[0])
                if s['phase']=='post':
                    post(s)
                    continue
                cleanup(s)
                if (ROOT/'pause').exists() or (PILOTS/'stop').exists():
                    s['paused']=True
                    save(s)
                    return
                s['paused']=False
                if s['phase']=='fit':
                    train(s)
                    continue
                if s['phase']!='play':raise ValueError(s['phase'])
                model=s['trial'] or s['models'][s['seed']]
                if digest(Path(model['checkpoint']))!=model['checkpoint_sha256']:raise ValueError('Model changed')
                for key in ('checkpoint','checkpoint_sha256'):s[key]=model[key]
                save(s)
                finish(s,play(s))
        except Exception as e:
            s['error']=str(e)
            save(s)
            raise

if __name__=='__main__':main()
