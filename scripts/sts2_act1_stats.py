"""Index accepted screenshot/action pairs through the first boss, grouped by seed."""
from collections import Counter,defaultdict
import json
from sts2_mouse_queue import DATA,atomic

def reserved_seeds():
    plan=DATA.parents[1]/'outputs/sts2-act1-epoch1/holdout-plan.json'
    return set(json.loads(plan.read_bytes())['seeds']) if plan.exists() else set()

def main():
    runs=json.loads((DATA/'mouse-progress.json').read_bytes())['selected']
    reserved=reserved_seeds()
    runs={seed:info for seed,info in runs.items() if seed not in reserved}
    pairs=[]
    floors=Counter()
    seeds=defaultdict(set)
    actions=Counter()
    cards=Counter()
    bosses=Counter()
    counts=Counter()
    passed=[]
    for seed,info in runs.items():
        folder=DATA/info['directory']
        states={p.stem:p.with_suffix('.state').read_text().splitlines() for p in folder.glob('*.ack')}
        counts['raw']+=len(states)
        if (folder/'act1.floor').exists() or any(int(lines[0].split()[1])>=18 for lines in states.values()):passed.append(seed)
        mouse={r['image']:r['controls'] for r in map(json.loads,(folder/'mouse-v2.jsonl').read_bytes().splitlines())}
        for row in map(json.loads,(folder/'flow-v2.jsonl').read_bytes().splitlines()):
            path=folder/row['image']
            state=states[path.stem]
            floor=int(state[0].split()[1])
            counts['all_valid']+=1
            op=mouse[path.name][0]
            if floor>17 or (floor==17 and op.startswith('map:')):continue
            assert path.is_file() and len(row['action'])==32
            if floor==17 and any(s.startswith('enemy:') for s in state):
                bosses[seed]+=1
            actions[op.split(':')[0]]+=1
            if op.startswith('hand:'):cards[op.split(':')[2]]+=1
            floors[floor]+=1
            seeds[floor].add(seed)
            pairs.append(json.dumps(dict(image=path.relative_to(DATA).as_posix(),action=row['action'])))
    stats=dict(runs=len(runs),**counts,act1=len(pairs),passed=passed,by_floor={i:[floors[i],len(seeds[i])] for i in sorted(floors)},actions=actions,boss_combat=bosses,top_cards=cards.most_common(5))
    atomic(DATA/'act1-flow.jsonl',''.join(r+'\n' for r in pairs))
    atomic(DATA/'act1-stats.json',json.dumps(stats,indent=2))
    print(stats)

if __name__=='__main__':main()
