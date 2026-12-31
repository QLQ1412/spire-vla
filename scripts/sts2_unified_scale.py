"""Nested seed subsets. Same network and epoch schedule, no test-set selection."""
import argparse,hashlib,json,random
import torch
import sts2_unified as u


def run(n):
    audit=[json.loads(r) for r in (u.ROOT/'audit-train.jsonl').read_bytes().splitlines()]
    rows=u.read('train')
    assert [r['image'] for r in rows]==[r['image'] for r in audit]
    seeds=sorted({r['seed'] for r in audit})
    random.Random(42).shuffle(seeds)
    chosen=seeds[:n]
    keep=[i for i,r in enumerate(audit) if r['seed'] in chosen]
    manifest=json.dumps(dict(seeds=chosen,rows=len(keep),manifest=json.loads((u.ROOT/'manifest.json').read_bytes())),indent=2)
    dest=u.ROOT/f'scale-{n}-{hashlib.sha256(manifest.encode()).hexdigest()[:10]}'
    dest.mkdir(exist_ok=True)
    u.atomic(dest/'subset.json',manifest)
    u.train(12,out=dest,keep=keep)


if __name__=='__main__':
    torch.set_num_threads(3)
    p=argparse.ArgumentParser()
    p.add_argument('n',type=int,choices=[14,29])
    run(p.parse_args().n)
