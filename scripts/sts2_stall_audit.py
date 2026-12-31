"""Recheck recorded teacher stalls without touching a game, controller or dataset."""
import json
from collections import Counter
from pathlib import Path
from sts2_decision import decode,DATA
from sts2_execution import resolve,ordered_foe
from sts2_ground_cache import BASE,rows_for,atomic


def classify(header,cmd):
    if header[2]=='CombatRoom':
        return 'reward' if cmd.startswith(('reward:','NCardRewardAlternativeButton:')) else 'combat'
    return header[2]


def audit():
    queue=json.loads((DATA/'mouse-progress.json').read_bytes())
    stalls=[]
    for seed,row in queue['selected'].items():
        if row['result']!='stalled':continue
        d=DATA/row['directory']
        cmds=sorted(d.glob('*.cmd'))
        decisions=sorted(d.glob('*.decision'))
        if not cmds or not decisions or not (d/'state').exists():continue
        p=decisions[-1]
        cmd=cmds[-1].read_text().split()[1]
        st=(d/'state').read_text().splitlines()
        v=decode(json.loads(p.read_bytes()))
        dest=resolve(v,st)
        keys=[s.split()[0] for s in st[1:]]
        tie=False
        if dest and v.verb=='PLAY_CARD' and ' enemy:' in dest:
            suffix=':'+dest.split()[-1].split(':',2)[2]
            tie=sum(k.startswith('enemy:') and k.endswith(suffix) for k in keys)>1
            if tie:
                foe=ordered_foe(v.frame,int(v.action[4]),keys)
                assert dest.endswith(' '+foe)
                assert not ordered_foe(v.frame,int(v.action[4]),[k for k in keys if k!=foe])
        stalls.append(dict(seed=seed,folder=d.name,floor=int(st[0].split()[1]),phase=classify(st[0].split(),cmd),
                           last_cmd=cmd,received=cmds[-1].with_suffix('.ack').exists(),
                           decision=v.verb,submitted=p.with_suffix('.cmd').exists(),resolved_now=dest,tie=tie))
    stats=Counter()
    for r in rows_for('train')+rows_for('finish'):
        p=DATA/r['image']
        cmd=p.with_suffix('.cmd').read_text().split()[1:]
        if len(cmd)!=2 or not cmd[1].startswith('enemy:'):continue
        v=decode(json.loads(p.with_suffix('.decision').read_bytes()))
        lines=p.with_suffix('.state').read_text().splitlines()
        keys=[s.split()[0] for s in lines[1:]]
        stats['attacks']+=1
        stats['resolved_exact']+=int(resolve(v,lines)==' '.join(cmd))
        if sum(k.startswith('enemy:') for k in keys)>1:
            stats['multi']+=1
            stats['order_match']+=int(ordered_foe(v.frame,int(v.action[4]),keys)==cmd[1])
    summary=dict(phases=Counter(a['phase'] for a in stalls),unsubmitted=sum(not a['submitted'] for a in stalls),
                 now_resolved_ties=sum(a['tie'] for a in stalls),controls=stats)
    print(summary)
    atomic(BASE/'teacher-stalls.json',json.dumps(dict(summary=summary,stalls=stalls),indent=2))


if __name__=='__main__':audit()
