"""Run offline evaluation sequentially to keep GPU and host memory bounded."""
import argparse
import hashlib
import json
import msvcrt
import subprocess
import sys
import time
from sts2_mouse_queue import DATA,atomic

ROOT = DATA.parents[1]
OUT = ROOT/'outputs/sts2-act1-epoch1'
SPATIAL = ROOT/'outputs/sts2-spatial'


def step(tag,script,*args):
    print(time.strftime('%H:%M:%S'),tag,flush=True)
    atomic(OUT/'analysis-status.json',json.dumps(dict(stage=tag,updated=time.time())))
    with (OUT/(tag+'.log')).open('a',encoding='utf8') as log:
        subprocess.run([sys.executable,'-u',ROOT/'scripts'/('sts2_'+script+'.py'),*args],
                       cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)


def evaluate(name):
    is_test = name=='test'
    extra = ['--test-manifest',OUT/'holdout.jsonl'] if is_test else []
    if is_test:
        if not (OUT/'holdout-report.json').exists():
            step('seal','holdout')
        digest = hashlib.sha256((OUT/'holdout.jsonl').read_bytes()).hexdigest()
        if digest!=json.loads((OUT/'holdout-report.json').read_bytes())['sha256']:
            raise ValueError('Test split mismatch')
        baseline = OUT.parent/'sts2-baseline'/('test-'+digest)/'metrics.json'
        if not baseline.exists() or json.loads(baseline.read_bytes())['test_sha256']!=digest:
            step('nearest-test','visual_baseline',*extra)
        if (OUT/'eval-test.json').exists() and json.loads((OUT/'eval-test.json').read_bytes())['test_sha256']!=digest:
            raise ValueError('Previous test report used another split')
    if not ((OUT/f'eval-{name}.json').exists() and (OUT/f'pred-{name}.jsonl').exists()):
        step('qwen-'+name,'flow_eval','--output',OUT/f'eval-{name}.json',
             '--predictions',OUT/f'pred-{name}.jsonl',*extra)
    step('review-'+name,'flow_review','--predictions',OUT/f'pred-{name}.jsonl',
         '--output',OUT/f'review-{name}.html',*extra)
    if not is_test:
        step('encoder-check','spatial_cache','--check','val')
        step('cache-val','spatial_cache','val','train')
        step('fit-spatial','spatial_flow')
    else:
        step('cache-test','spatial_cache','test')
    step('spatial-'+name,'spatial_eval',name)
    step('review-spatial-'+name,'flow_review','--predictions',SPATIAL/f'pred-{name}.jsonl',
         '--output',SPATIAL/f'review-{name}.html',*extra)
    step('prior-'+name,'spatial_prior',name)
    step('review-prior-'+name,'flow_review','--predictions',SPATIAL/f'prior-pred-{name}.jsonl',
         '--output',SPATIAL/f'prior-review-{name}.html',*extra)
    atomic(OUT/'analysis-status.json',json.dumps(dict(stage='completed-'+name,updated=time.time())))
    print(time.strftime('%H:%M:%S'),'completed',name,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split',choices=['val','test'])
    name = parser.parse_args().split
    with (OUT/'analysis.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        deadline = time.monotonic()+2*3600
        while not (OUT/'done.json').exists():
            if (time.monotonic()>deadline or
                    json.loads((DATA/'act1-pipeline.json').read_bytes())['stage']!='training'):
                raise RuntimeError('Training incomplete')
            time.sleep(20)
        try:
            evaluate(name)
        except subprocess.CalledProcessError:
            record = json.loads((OUT/'analysis-status.json').read_bytes())
            atomic(OUT/'analysis-status.json',json.dumps(dict(record,failed=True)))
            raise
