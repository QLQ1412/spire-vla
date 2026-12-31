"""Regression plus a paired previously unused seed. No automatic promotion."""
import time
import sts2_lab_trials as lab
from sts2_lab_trials import regular,LAB
from sts2_selfplay_loop import OUT,digest,PILOTS

def main():
    lab.ROOT=OUT/'retry-v1'
    lab.JOURNAL=lab.ROOT/'journal.json'
    info=regular.read(LAB/'retry.json')
    file=LAB/'retry.hybrid.pt'
    if digest(file)!=info['sha'] or info['val']['rejected'] or info['val']['changes'] or info['val']['hit']<379:
        raise RuntimeError('Retry validation failed')
    seed='8WJ7M4K2Q6A'
    if list(PILOTS.glob('batch-*/'+seed)):raise RuntimeError('Used pilot seed')
    for p in [*LAB.parent.glob('audit-*.jsonl'),LAB.parent/'expansion/train.jsonl']:
        if seed.encode() in p.read_bytes():raise RuntimeError('Overlapping seed')
    base=regular.FROZEN/'final.pt'
    original=regular.read(LAB/'lock.json')['baseline']
    if digest(base)!=original:raise RuntimeError('Updated baseline')
    retry=('retry',file,info['sha'])
    plan=[(*retry,'AAEE3592132'),(*retry,'D13B67C1AF1'),('qwen',base,original,seed),(*retry,seed)]
    for _ in range(120):
        s=regular.read(regular.JOURNAL)
        if s.get('paused') or s.get('error') or lab.PAUSE.exists():raise RuntimeError('Trainer unhealthy or paused')
        if s.get('active'):return lab.main(experiment=plan)
        time.sleep(5)
    raise RuntimeError('No game boundary')
if __name__=='__main__':main()
