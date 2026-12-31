"""Orchestrate live decisions, UI execution, and independent dataset export."""
import time,json
from sts2_decision import DATA,decode
from sts2_execution import resolve,submit,needs_shop_scroll
from sts2_navigation import Navigation
from sts2_samples import Collector

def run(save):
    import msvcrt
    import shutil
    mixed=None
    lock=(DATA/'mouse-driver.lock').open('a+b')
    lock.seek(0)
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    previous=None
    count=0
    flag=DATA/'teacher.active'
    until=time.monotonic()+180
    while time.monotonic()<until:
        try:
            if not flag.exists():
                if previous and (previous/'ended').exists():
                    save(previous)
                    previous=None
                    count=0
                if (DATA/'teacher.stop').exists():
                    return
                time.sleep(.5)
                continue
            d=DATA/flag.read_text().strip()
            if shutil.disk_usage(DATA).free < 15_000_000_000:
                (DATA/'teacher.stop').write_text('disk reserve')
                return
            if not (d/'protocol').exists():time.sleep(.3);continue
            if previous and previous!=d:
                save(previous)
                count=0
            if previous!=d:
                nav=Navigation()
                stable=None
                stable_since=0
                retried={}
                scrolls={}
                last=time.monotonic()
            previous=d
            completed=len(list(d.glob('*.ack')))
            if completed>=count+10:
                save(d)
                count=completed
            if time.time()-flag.stat().st_mtime > 90:
                save(d)
                return
            until=time.monotonic()+90
            if (DATA/'teacher.stop').exists():
                save(d)
                return
            files=sorted(d.glob('*.decision'))
            if (d/'state').exists() and not (d/'request').exists():
                lines=(d/'state').read_text().splitlines()
                if not lines:
                    time.sleep(.2)
                    continue
                f=files[-1] if files else None
                policy=None
                retry=False
                if f and not f.with_suffix('.cmd').exists() and not f.with_suffix('.discard-requested').exists():
                    decision=decode(json.loads(f.read_bytes()))
                    policy=resolve(decision,lines)
                    if policy is None and needs_shop_scroll(decision,lines):
                        if time.monotonic()-last>=3 and scrolls.get(f,0)<4:
                            scrolls[f]=scrolls.get(f,0)+1
                            submit(d,f,'scroll_shop_cards','scroll_recovery',decision.floor)
                            last=time.monotonic()
                        time.sleep(.3)
                        continue
                    if policy and policy.startswith('NPotionHolder:'):
                        if decision.verb=='USE_POTION':
                            nav.arm_potion(lines,policy)
                            policy=policy.split()[0]
                now=time.monotonic()
                if f and not policy and f.with_suffix('.cmd').exists() and now-last>=5:
                    sent=f.with_suffix('.cmd').read_text().split()[1:]
                    if (len(sent)==1 and sent[0].startswith(('map:','event:PROCEED','NProceedButton:','NEndTurnButton:'))
                            and retried.get(f,0)<2 and resolve(json.loads(f.read_bytes()),lines)==sent[0]):
                        policy=sent[0]
                        retry=True
                cmd=nav.choose(lines,policy,now-last)
                if cmd and cmd.startswith(('map:','event:PROCEED','NProceedButton:','NRestSiteButton:')):
                    signature=(f,next((s for s in lines if s.startswith(cmd+' ')),None))
                    if stable!=signature:
                        stable=signature
                        stable_since=now
                    if now-stable_since<.6:
                        time.sleep(.15)
                        continue
                if cmd:
                    if retry:retried[f]=retried.get(f,0)+1
                    helper=retry or cmd!=policy or cmd.startswith('NPotionHolder:')
                    if cmd.startswith('NPotionHolder:') and f and policy==cmd:
                        f.with_suffix('.discard-requested').write_text(cmd)
                    source='retry' if retry else 'navigation' if helper else 'teacher_mouse'
                    if helper and cmd.startswith('NRestSiteButton:'):source='rest_recovery'
                    if helper and (d/'protocol').read_text().strip()=='mouse-v2':
                        if ((cmd.startswith(('map:','NProceedButton:')) and nav.tries[cmd]>=2)
                                or (cmd.startswith(('NTreasureRoomRelicHolder:','NMerchantButton:')) and nav.tries[cmd]>=1)):
                            source='control_recovery'
                    if source=='teacher_mouse' and cmd.startswith('hand:') and (d/'mixed').is_file():
                        try:
                            from sts2_mixed import RollIn
                            if mixed is None:mixed=RollIn()
                            alternative=mixed.choose(f,lines,cmd) if mixed else None
                        except Exception as error:
                            print('Roll-in disabled',repr(error),flush=True)
                            mixed=False
                            alternative=None
                        if alternative:
                            source='student_rollin'
                            cmd=alternative
                            f.with_suffix('.discard-requested').write_text('student roll-in')
                    submit(d,f,cmd,source,int(lines[0].split()[1]))
                    nav.record(cmd)
                    last=time.monotonic()
                    if helper:time.sleep(.6)
            time.sleep(.26)

        except (OSError, json.JSONDecodeError) as exc:
            print('retry file access',repr(exc))
            time.sleep(.15)

def main():
    collector=Collector()
    try:run(collector.submit)
    finally:collector.close()

if __name__=='__main__':main()
