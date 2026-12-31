"""Read-only session observer. Training does not wait for video or diagnostics."""
import json,subprocess,sys,shutil,time
from pathlib import Path
from sts2_turn_watch import BASE,OUT,record,ROOT
from collections import deque
from sts2_protocol_audit import measure,summary,write
from sts2_dashboard import refresh

def run(script,*args):
    return subprocess.run([sys.executable,'-u',str(BASE/'scripts'/script),*args],cwd=BASE,
                          creationflags=subprocess.CREATE_NO_WINDOW).returncode

def export_if_ready(folder):
    result=folder/'film-result.json'
    if not result.exists():return False
    r=json.loads(result.read_bytes())
    if r['result']['reason']!='act1_complete':return False
    if time.time()-result.stat().st_mtime<4:return False
    seed=r['seed']
    if not seed.isalnum() or r.get('session')!=folder.name:return False
    tag=f'boss-{seed}-{folder.name[:6]}-4x'
    dest=OUT.parents[1]/'sts2-film'/(tag+'.mp4')
    if dest.exists():return True
    rc=run('sts2_film.py',str(folder),'--speed','4','--tag',tag)
    print('film',tag,rc,flush=True)
    return True

def observe(token):
    if len(token)!=32 or any(c not in '0123456789abcdef' for c in token):raise ValueError('session')
    folder=BASE/'data/sts2-validation/online'/token
    ROOT.mkdir(exist_ok=True)
    last=-1
    group=-1
    verification=None
    exported=False
    latency=deque(maxlen=512)
    while not (folder/'done').exists() and not (OUT/'pause').exists():
        s=json.loads((OUT/'live.json').read_bytes())
        if s['session']!=token or time.time()-s['time']>240 or s['phase'] in ('error','paused'):break
        if shutil.disk_usage(OUT).free<22_000_000_000:break
        prev=last
        for path in sorted(folder.glob('*.ready')):
            i=int(path.stem)
            if i<=last:continue
            try:
                record(folder,i,s['seed'])
                if i:
                    event=measure(folder,i)
                    if event:latency.append(event)
            except FileNotFoundError:pass
            last=i
        if prev!=last:
            write(OUT/'protocol-audit.json',dict(session=token,summary=summary(latency),recent=list(latency)))
            try:refresh(s)
            except (OSError,ValueError,KeyError) as error:print('dashboard',error,flush=True)
        if not exported:exported=export_if_ready(folder)
        result=s.get('last_verify') or {}
        info=result.get('proposal') or {}
        latest=(result.get('group'),result.get('variant'),info.get('matcher'),info.get('node'))
        changed=group!=s['groups']
        if changed or latest!=verification:
            verification=latest
            group=s['groups']
            print('group',group,flush=True)
            run('sts2_online_report.py')
            if changed and (OUT/'group-cache').exists():run('sts2_grpo_ablation.py')
        time.sleep(1.5)

if __name__=='__main__':observe(sys.argv[1])
