"""Finish the two recurrent arms after the initial three trials and one regular game."""
import os,time
import sts2_lab_trials as lab
from sts2_lab_trials import LAB,ROOT,JOURNAL,regular,write,PAUSE,PILOTS,digest

def schedule():
    scoreboard=regular.read(LAB/'sequential.json')
    scoreboard['adapted']=regular.read(LAB/'adapted-score.json')
    plan=[]
    for name in ['temporal','adapted']:
        p=LAB/(name+'.student.pt')
        result=scoreboard[name]
        if digest(p)!=result['sha'] or result['val']['rejected'] or result['val']['hit']<395:
            raise ValueError(name)
        plan.append((name,p,result['sha']))
    pending=ROOT/'pending.json'
    with pending.open('x') as f:f.write('{}')
    initial=regular.read(JOURNAL)
    token=initial['token']
    order=[a for a,_,_ in plan]
    write(pending,dict(pid=os.getpid(),plan=order,stage='queued'))
    deadline=time.monotonic()+6*3600
    while time.monotonic()<deadline:
        old=regular.read(JOURNAL)
        s=regular.read(regular.JOURNAL)
        if (old['token']!=token or old.get('error') or s.get('error') or (ROOT/'stop').exists()
                or PAUSE.exists() or (PILOTS/'stop').exists()):break
        if old['phase']=='done' and not s.get('paused') and s.get('active') and not s.get('trial'):
            write(pending,dict(pid=os.getpid(),plan=order,stage='handover'))
            return lab.main(resume_plan=plan)
        time.sleep(8)
    write(pending,dict(pid=os.getpid(),plan=order,stage='stopped'))

if __name__=='__main__':schedule()
