"""One finite comparison on a new seed between completed training games."""
import json,msvcrt,os,shutil,time,uuid,traceback
from pathlib import Path
from sts2_selfplay_loop import BASE,PILOTS,OUT,play,result,write,digest,export_success
from sts2_selfplay_storage import remove_failed_video
import sts2_continual as regular

LAB=BASE/'outputs/sts2-unified/small-lab'
ROOT=OUT/'lab-v1'
JOURNAL=ROOT/'journal.json'
SEED='7Q4C8TA26XZ'
PAUSE=regular.ROOT/'pause'

def configs():
    lock=regular.read(LAB/'lock.json')
    info=regular.read(LAB/'bundles.json')
    plan=[('rank',LAB/'rank.student.pt',info['rank']['sha']),
          ('qwen',regular.FROZEN/'final.pt',lock['baseline']),
          ('fast',LAB/'fast.student.pt',info['fast']['sha'])]
    for key,path,sha in plan:
        if digest(path)!=sha:raise ValueError(key)
    for p in [*(LAB.parent.glob('audit-*.jsonl')),LAB.parent/'expansion/train.jsonl']:
        if SEED.encode() in p.read_bytes():raise RuntimeError('Overlapping seed')
    return plan

def elapsed_ms(d):
    vals=sorted(regular.read(p.with_suffix('.json'))['latency_ms'] for p in d.glob('*.ack'))
    return vals[len(vals)//2] if vals else None

def trial(s,plan):
    for entry in plan[len(s['games']):]:
        tag,path,sha=entry[:3]
        trial_seed=entry[3] if len(entry)>3 else SEED
        s['seed']=trial_seed
        if PAUSE.exists() or (PILOTS/'stop').exists() or (ROOT/'stop').exists():return
        if shutil.disk_usage(ROOT).free<25_000_000_000:raise RuntimeError('Low free disk')
        s.update(checkpoint=str(path),checkpoint_sha256=sha,trial=tag,phase='play')
        write(JOURNAL,s)
        d=play(s)
        g=dict(seed=trial_seed,checkpoint_sha256=sha,batch=d.name)
        # This seed is intentionally outside the continual trainer's allow-list.
        cfg=regular.read(d/'settings.json')
        if (cfg.get('run_token')!=s['token'] or cfg['weights']!=sha or cfg['seeds']!=[trial_seed]
              or (d/'error.log').exists() or not (d/'done').is_file()):raise RuntimeError('Pilot integrity')
        g.update(result(d,trial_seed))
        if not g['success'] and (g['outcome'] not in regular.FAIL or not g['actions']):
            raise RuntimeError('Interrupted trial')
        g.update(model=tag,median_ms=elapsed_ms(d/trial_seed))
        s['active']=None
        s['games'].append(g)
        write(JOURNAL,s)
        if g['success']:
            export_success(s)
            if s.get('video'):g['video']=s.pop('video')
        else:remove_failed_video(d,trial_seed,apply=True)
        write(JOURNAL,s)
        print(g,flush=True)
    s.update(phase='done')
    write(JOURNAL,s)

def main(resume_plan=None,experiment=None):
    ROOT.mkdir(exist_ok=True)
    plan=experiment if experiment is not None else configs()
    if resume_plan is None and (JOURNAL.exists() or (not experiment and list(PILOTS.glob('batch-*/'+SEED)))):
        raise RuntimeError('This comparison is one-time only')
    old=regular.read(regular.JOURNAL)
    if old.get('paused') or old.get('error') or not old.get('active'):
        raise RuntimeError('Require a healthy active game for handover')
    token=uuid.uuid4().hex
    s=dict(schema=2,seed=SEED,token=token,pid=os.getpid(),phase='wait',games=[],active=None,
           run_dir=str(ROOT),plan=[row[0] for row in plan],
           seeds=[row[3] if len(row)>3 else SEED for row in plan])
    if resume_plan:
        s=regular.read(JOURNAL)
        if (s['phase']!='done' or s.get('error') or s['seed']!=SEED or s['active']
            or [g['model'] for g in s['games']]!=[a for a,_,_ in plan]):
            raise RuntimeError('First comparison must be complete')
        plan+=resume_plan
        token=s['token']
        s.update(phase='wait',pid=os.getpid(),plan=[a for a,_,_ in plan])
    with PAUSE.open('x',encoding='ascii') as p:p.write(token)
    write(JOURNAL,s)
    resumed=False
    try:
        with (regular.ROOT/'driver.lock').open('a+b') as lock:
            while True:
                lock.seek(0)
                try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
                except OSError:
                    if not PAUSE.exists() or PAUSE.read_bytes()!=token.encode():return
                    time.sleep(3)
                    continue
                break
            paused=regular.read(regular.JOURNAL)
            if not paused.get('paused') or paused.get('active') or paused.get('error'):
                raise RuntimeError('Training did not stop at a safe boundary')
            if not PAUSE.exists() or PAUSE.read_bytes()!=token.encode():return
            PAUSE.unlink()
            resumed=True
            os.environ['STS2_SELFPLAY_TOKEN']=token
            trial(s,plan)
    except Exception as exc:
        s['error']=str(exc)
        write(JOURNAL,s)
        traceback.print_exc()
    finally:
        if PAUSE.is_file() and PAUSE.read_bytes()==token.encode():PAUSE.unlink()
        if resumed and not PAUSE.exists() and not (PILOTS/'stop').exists():
            # Resume in this same hidden process, preserving the original journal and model.
            print('return to continual training',flush=True)
            regular.main()

if __name__=='__main__':main()
