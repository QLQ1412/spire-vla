"""Attribute combat failures offline. Never import this module from a policy."""
from collections import Counter
from pathlib import Path
import json
from sts2_flow_eval import DATA,atomic


def observations(d):
    for p in sorted(d.glob('[0-9]*.state')):
        if not p.with_suffix('.json').exists():continue
        lines=p.read_text().splitlines()
        header=lines[0].split()
        hand=[(int(s.split()[1]),s.split()[0].split(':')[-1]) for s in lines if s.startswith('hand:')]
        enemies=[(int(s.split()[1]),int(s.split()[2]),s.split()[0]) for s in lines if s.startswith('enemy:')]
        ready=any(s.startswith('NEndTurnButton:') for s in lines)
        ev=json.loads(p.with_suffix('.json').read_bytes())['events']
        gesture=[(e['x'],e['y']) for e in ev if e['kind']!='move'] if p.with_suffix('.ack').exists() else []
        yield dict(id=p.stem,header=header,floor=int(header[1]),hp=int(header[3]),turn=int(header[5]),
                   energy=int(header[6]),block=int(header[7]),hand=hand,enemies=enemies,ready=ready,gesture=gesture)


def analyze(d):
    stats=Counter()
    cases=[]
    rows=[s for s in observations(d) if s['gesture']]
    for a,b in zip(rows,rows[1:]):
        if not a['enemies']:continue
        (x,y),(u,v)=a['gesture']
        drag=abs(x-u)+abs(y-v)>200
        combat_changed=a['floor']!=b['floor'] or a['turn']!=b['turn'] or not b['enemies']
        same=(not combat_changed and a['header']==b['header'] and
              [n for _,n in a['hand']]==[n for _,n in b['hand']] and
              [n for _,_,n in a['enemies']]==[n for _,_,n in b['enemies']])
        stats['combat']+=1
        if not a['ready']:stats['in_transition']+=1
        if drag:
            stats['drags']+=1
            dx,card=min(((abs(x-p),name) for p,name in a['hand']),default=(999,'NONE'))
            if same:reason='unchanged_drag'
            elif combat_changed and b['enemies']:reason='turn_transition'
            else:reason='changed_drag'
            stats[reason]+=1
            if reason=='changed_drag':continue
        else:
            card=None
            stats['clicks']+=1
            if same:reason='unchanged_click'
            elif combat_changed and a['energy']>0:reason='end_with_energy'
            else:reason='other_click'
            stats[reason]+=1
            if reason=='other_click':continue
        cases.append(dict(id=a['id'],floor=a['floor'],kind=reason,energy=a['energy'],card=card,ready=a['ready'],
                          hand=[n for _,n in a['hand']],xy=a['gesture']))
    return dict(seed=d.name,counts=stats,cases=cases)


if __name__=='__main__':
    data={}
    for b in sorted((DATA/'flow-pilot').glob('batch-*')):
        if not (b/'settings.json').exists():continue
        model=json.loads((b/'settings.json').read_bytes())['model']
        if model not in ('stable','focus','tempo','camp','trail','rescue','draw','shared','context','supervised','auxiliary'):continue
        data[b.name]=[analyze(d) for d in b.iterdir() if d.is_dir()]
        for r in data[b.name]:
            print(model,r['seed'],dict(r['counts']),Counter(a['card'] for a in r['cases'] if a['kind']=='unchanged_drag'))
    atomic(DATA/'flow-pilot/combat.json',json.dumps(data,indent=2))
