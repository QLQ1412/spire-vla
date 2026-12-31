"""Offline comparison against candidate actions in the original teacher records."""
from collections import Counter
import json
from sts2_decision import decode,Table,Verb,vocab
from sts2_flow_eval import DATA,OUT,atomic

ROOT=OUT.parent/'sts2-diagnostics'


def analyze(file):
    items=list(map(json.loads,file.read_bytes().splitlines()))
    counts=Counter()
    misses=Counter()
    mass=0.
    for r in items:
        p=DATA/r['image']
        log=json.loads(p.with_suffix('.decision').read_bytes())
        f=decode(log).frame
        actions={}
        for a,prob in zip(f.actions,log['probabilities'],strict=True):
            if a[0]!=Verb.PLAY_CARD:continue
            c=f.table(Table.CARDS)[a[3]]
            name=f"hand:{c[2]}:{vocab.name('card',int(c[4]))}"
            dest='playzone'
            if a[4]>=0:
                foe=f.table(Table.CREATURES)[a[4]]
                dest=f":{vocab.name('monster',int(foe[3]))}:{int(foe[4])}"
            key=(name,dest)
            actions[key]=max(actions.get(key,0.),prob)
        def score(pair):
            return max((v for (card,dest),v in actions.items() if card==pair[0] and pair[1] and pair[1].endswith(dest)),default=-1.)
        best=score(r['command'])
        if best<=0:
            counts['unresolved_reference']+=1
            continue
        counts['n']+=1
        s=score((r['held'],r['release']))
        if s<0:
            counts['unresolved_prediction']+=1
            misses[str(r['held']).split(':')[-1]]+=1
            continue
        counts['in_candidate_list']+=1
        counts['top3']+=int(sum(v>s for v in actions.values())<3)
        counts['within_half_best']+=int(s>=.5*best)
        mass+=s/best
    result=dict(source=file.name,counts=counts,missing=misses,mean_relative_preference=mass/max(1,counts['n']))
    atomic(ROOT/(file.stem+'-rank.json'),json.dumps(result,indent=2))
    print(file.name,dict(counts),round(result['mean_relative_preference'],4),misses.most_common(5))


if __name__=='__main__':
    for tag in ['focus','blend']:
        for p in ROOT.glob('test-'+tag+'-pred-test-*.jsonl'):analyze(p)
