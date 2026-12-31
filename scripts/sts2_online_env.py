"""Exclusive, local training environment. No state is passed to the vision policy."""
from pathlib import Path
from contextlib import contextmanager
import os,time,json,uuid,subprocess,shutil,msvcrt,hashlib,sys
from sts2_mouse_queue import DATA,atomic
from sts2_frame import FrameChannel

BASE=DATA.parents[1]
OUT=BASE/'outputs/sts2-selfplay/online-grpo'
RUN=DATA/'online'
PAUSE=OUT.parent/'continuous-v1/pause'

def check():
    if any(p.exists() for p in [OUT/'pause',DATA/'nodes/stop',DATA/'flow-pilot/stop']):raise InterruptedError('Paused')
    if not PAUSE.exists() or PAUSE.read_text().strip()!='online-node-grpo':raise InterruptedError('Interlock changed')
    if shutil.disk_usage(DATA).free<20_000_000_000:raise InterruptedError('Disk reserve')

def read(p):return json.loads(p.read_bytes())

def latency_summary(times):
    if not times:return dict(n=0)
    import numpy as np
    return dict(n=len(times),p50=round(float(np.median(times)),2),
                p90=round(float(np.quantile(times,.90)),2),mean=round(float(np.mean(times)),2))

def validate_receipt(env,seq):
    if env.get('protocol')!=2 or env.get('seq')!=seq:raise ValueError('Mismatched observation')
    if env['complete']!=(env['actIndex']==1 and not env['dead']):raise ValueError('Inconsistent act')
    if env['readyForCommand']!=(not env['dead'] and not env['complete']):raise ValueError('Readiness conflict')
    if env['map'] and not env['readyForCommand']:raise ValueError('Terminal map')

def write(p,data):atomic(p,json.dumps(data,indent=2,allow_nan=False))

def paced(action,factor):
    # Change the play clock only. Keep all positions, button edges and relative timing.
    if not .5<=factor<=1:raise ValueError('Invalid speed setting')
    total=sum(row[3] for row in action[1:])
    if total<.80 or total>4 or factor==1:return action
    rate=max(factor,.8/total)
    return [[x,y,b,t*rate] for x,y,b,t in action]

def mapkey(s):
    # Compare game progression, inventory and both RNG streams. Ignore elapsed time.
    player=s['players'][0]
    obj={k:s.get(k) for k in ('current_act_index','visited_map_coords','rng','odds','events_seen')}
    obj['player']={k:player.get(k) for k in ('current_hp','max_hp','deck','gold','potions','relics','rng')}
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()

class ReceiptTimeout(TimeoutError):
    """The action may have reached the game. Never retransmit it."""

def game_exited(pid):
    if type(pid) is not int or pid<=0:return False
    result=subprocess.run(['pwsh','-NoProfile','-NonInteractive','-Command',
        f"if (Get-Process -Id {pid} -ErrorAction SilentlyContinue) {{exit 0}} else {{exit 3}}"],
        timeout=10,creationflags=subprocess.CREATE_NO_WINDOW)
    return result.returncode==3

class Game:
    def __init__(self):
        self.token=uuid.uuid4().hex
        self.d=RUN/self.token
        self.d.mkdir(parents=True)
        self.i=0
        self.pid=None
        self.rate=1.
        self.ready=False
        self.fast_drag=False
        self.turn_trial=False
        self.observer=None
        self.audit_attempts=0
        self.times=[]
        self.frames=FrameChannel()
        atomic(self.d/'arm',self.token)
    def launch(self):
        receipt=self.d/'launcher.pid'
        with receipt.open('w') as out:
            subprocess.run(['pwsh','-NoProfile','-NonInteractive','-File','scripts/sts2_online_start.ps1','-Session',self.token],
                cwd=BASE,stdout=out,check=True,timeout=40,creationflags=subprocess.CREATE_NO_WINDOW)
        self.pid=int(receipt.read_text().strip())
        print('session',self.token,'pid',self.pid,flush=True)
    def start_audit(self):
        if self.observer is not None and self.observer.poll() is None:return
        if self.audit_attempts>=2:return
        self.audit_attempts+=1
        try:
            with (self.d/'audit.log').open('ab') as log:
                self.observer=subprocess.Popen([sys.executable,'-u','scripts/sts2_session_audit.py',self.token],
                    cwd=BASE,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        except OSError as exc:
            print('Session diagnostics unavailable',exc,flush=True)
    def command(self,kind,**kwargs):
        check()
        path=self.d/f'{self.i:07}'
        self.i+=1
        start=time.monotonic()
        if kind=='act':
            if not self.ready:raise ValueError('Action without observation')
            self.ready=False
            kwargs['after']=self.i-2
            kwargs['action']=paced(kwargs['action'],self.rate)
            a=kwargs['action']
            down=next(r for r in a if r[2]>.5)
            kwargs['fastDrag']=self.fast_drag and self.rate<1 and down[1]-a[-1][1]>.2
            if self.turn_trial and self.rate<1 and .84<down[0]<.95 and .76<down[1]<.9 and abs(down[0]-a[-1][0])+abs(down[1]-a[-1][1])<.035:
                kwargs['turnTrial']=True
            if getattr(self,'boss_film',False):kwargs['recordBoss']=True
        write(path.with_suffix('.cmd'),dict(kind=kind,sharedRgb=self.frames.request(),**kwargs))
        deadline=time.monotonic()+(160 if self.i==1 else 90)
        while not path.with_suffix('.ready').exists():
            if (self.d/'error.log').exists():raise RuntimeError((self.d/'error.log').read_text())
            if (self.d/'done').exists() or time.monotonic()>deadline:
                raise ReceiptTimeout(f'Missing {kind} receipt {path} (pid={self.pid})')
            if (OUT/'pause').exists():raise InterruptedError('Pause requested')
            time.sleep(.035)
        if int((self.d/'pid').read_text())!=self.pid:raise RuntimeError('Session mismatch')
        env=read(path.with_suffix('.env'))
        validate_receipt(env,self.i-1)
        self.ready=env['readyForCommand']
        if env.get('stale'):self.turn_trial=False
        if kind=='act' and not env.get('stale'):
            a=kwargs['action']
            down=next(r for r in a if r[2]>.5)
            label='drag' if down[1]-a[-1][1]>.2 else 'click'
            self.times.append([label,self.rate,round(time.monotonic()-start,3),env['floor']])
            self.times=self.times[-512:]
            if self.i%8==0:write(OUT/'timings.json',self.times)
        obs=dict(env=env,png=self.frames.receive(path,env),snap=read(path.with_suffix('.save')) if env['map'] else None)
        if getattr(self,'boss_film',False) and kind=='act' and not env.get('stale'):
            receipts=self.d/getattr(self,'receipts','receipts')
            receipts.mkdir(exist_ok=True)
            shutil.copyfile(path.with_suffix('.csv'),receipts/(path.name+'.csv'))
            shutil.copyfile((self.d/f'{self.i-2:07}.env'),receipts/(path.name+'.env'))
        if self.i>14:
            # Only the ephemeral files of this live session. Preserve a small diagnostic tail.
            old=self.d/f'{self.i-15:07}'
            for ext in ('.png','.csv','.env','.hover','.cmd','.ready','.save'):
                old.with_suffix(ext).unlink(missing_ok=True)
        return obs
    def restore(self,s):
        obs=self.command('restore',seed=s['rng']['seed'],snapshot=s)
        if not obs['snap'] or mapkey(obs['snap'])!=mapkey(s):
            write(self.d/'restore-input.json',s)
            raise ValueError('Map or RNG restore mismatch')
        return obs
    def close(self):
        atomic(self.d/'stop','close')

@contextmanager
def exclusive():
    OUT.mkdir(parents=True,exist_ok=True)
    with (PAUSE.parent/'driver.lock').open('a+b') as lock:
        while True:
            check()
            lock.seek(0)
            try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            except OSError:
                time.sleep(3)
                continue
            break
        game=Game()
        try:
            game.launch()
            yield game
        finally:game.close()

def smoke():
    import copy
    with exclusive() as g:
        a=g.command('new',seed='8WJ7M4K2Q6A')
        print('map',a['env']['floor'],a['env']['map'],flush=True)
        assert a['snap'] is not None
        g.restore(a['snap'])
        print('initial map restored',flush=True)
        d=DATA/'flow-pilot/batch-639338828332358503/D13B67C1AF1'
        prior=read(next((d/'nodes').glob('0-2-*.save')))
        prior['visited_map_coords'].pop()
        obs=g.restore(prior)
        print('floor 1 restored',obs['env']['floor'],flush=True)
        action=read(d/'0025.json')['action']
        e=g.command('act',action=action)['env']
        print('clicked node',e['floor'],e['coord'],e['room'],e['hp'],flush=True)
        if e['floor']!=2 or e['map']:raise ValueError('Entry failed')
        print('SMOKE OK',flush=True)
if __name__=='__main__':smoke()
