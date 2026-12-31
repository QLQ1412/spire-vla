"""Compare the same held-out images across models, including executor rejections."""
from collections import Counter,defaultdict
import hashlib
import json
import numpy as np
from sts2_flow_eval import DATA,OUT,measure,atomic
from sts2_mouse_infer import decode


def summarize(rows):
    n = len(rows)
    result = dict(n=n)
    for k in ('both_32px','both_64px','accepted','executable_64px'):
        result[k] = round(sum(int(r[k]) for r in rows)/n,6)
    result['rejected'] = dict(Counter(r['reject'] for r in rows if r['reject']))
    return result


def main():
    raw = (OUT/'holdout.jsonl').read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest!=json.loads((OUT/'holdout-report.json').read_bytes())['sha256']:
        raise ValueError('Changed holdout')
    test = list(map(json.loads,raw.splitlines()))
    spatial = OUT.parent/'sts2-spatial'
    files = dict(qwen=OUT/'pred-test.jsonl',spatial=spatial/'pred-test.jsonl',
                 prior=spatial/'prior-pred-test.jsonl',
                 nearest=OUT.parent/'sts2-baseline'/('test-'+digest)/'predictions.jsonl')
    result = dict(test_sha256=digest,models={})
    metadata = {}
    for row in test:
        p = DATA/row['image']
        state = p.with_suffix('.state').read_text().splitlines()
        cmd = p.with_suffix('.cmd').read_text(encoding='utf8').split()[1:]
        keys = ['all','drag' if len(cmd)==2 else 'click','seed/'+(p.parent/'started').read_text().strip(),
                'action/'+'->'.join(c.split(':')[0] for c in cmd)]
        if int(state[0].split()[1])==17 and any(s.startswith('enemy:') for s in state):
            keys.append('boss')
        size = list(map(int,p.with_suffix('.meta').read_text().split()[1:3]))
        metadata[row['image']] = keys,size
    for name,file in files.items():
        rows = list(map(json.loads,file.read_bytes().splitlines()))
        lookup = {r['image']:r.get('action',r.get('prediction')) for r in rows}
        if len(rows)!=len(test) or lookup.keys()!=metadata.keys():
            raise ValueError(f'Image mismatch in {file}')
        groups = defaultdict(list)
        for r in test:
            keys,size = metadata[r['image']]
            action = lookup[r['image']]
            score = measure(r['action'],action,size)
            reject = decode(action,[0,0,*size]).get('rejected')
            if not reject:
                x = np.array(action)
                idx = np.flatnonzero(np.diff(x[:,2]>=.5))+1
                if x[idx,1].min()<.12:
                    reject = 'top bar'
            score.update(reject=reject,accepted=not reject,executable_64px=not reject and score['both_64px'])
            for k in keys:
                groups[k].append(score)
        result['models'][name] = {k:summarize(g) for k,g in groups.items()}
        print(name,{k:result['models'][name][k]['both_64px'] for k in ('all','click','drag','boss')},
              'after guards',result['models'][name]['all']['executable_64px'])
    atomic(OUT/'comparison.json',json.dumps(result,indent=2))


if __name__=='__main__':
    main()
