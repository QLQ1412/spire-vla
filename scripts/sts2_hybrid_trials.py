"""Finite, isolated comparison with the live base policy. Leave the original journal intact."""
import time
import sts2_lab_trials as lab
from sts2_lab_trials import LAB,regular
from sts2_selfplay_loop import OUT,digest

def main():
    lab.ROOT=OUT/'hybrid-v1'
    lab.JOURNAL=lab.ROOT/'journal.json'
    info=regular.read(LAB/'hybrid.json')
    file=LAB/'context.hybrid.pt'
    if (digest(file)!=info['sha'] or info['val']['rejected'] or info['val']['hit']<379):
        raise RuntimeError('Hybrid gate failed')
    plan=[('context',file,info['sha'],s) for s in ('7Q4C8TA26XZ','AAEE3592132','D13B67C1AF1')]
    for _ in range(120):
        s=regular.read(regular.JOURNAL)
        if s.get('paused') or s.get('error') or lab.PAUSE.exists():raise RuntimeError('Driver paused or unhealthy')
        if s.get('active'):return lab.main(experiment=plan)
        time.sleep(5)
    raise RuntimeError('No game boundary available')
if __name__=='__main__':main()
