"""Watch one verification batch. Retry only stable, unexecuted teacher actions."""
import json,time,sys
from pathlib import Path
from sts2_decision import DATA,decode,Table,G,vocab
from sts2_execution import resolve,submit

def choose(frame,lines):
    keys=[s.split()[0] for s in lines[1:]]
    fields=lines[0].split()
    if frame.floor!=int(fields[1]):return
    cmd=resolve(frame,lines)
    if cmd and not cmd.startswith(('NPotionHolder:','NRestSiteButton:')):return cmd
    if frame.verb=='PLAY_CARD' and frame.frame.gvals[G.COMBAT_ROUND]==int(fields[5]):
        action=frame.action
        cards=frame.frame.table(Table.CARDS)
        hand=[f"hand:{c[2]}:{vocab.name('card',int(c[4]))}" for c in cards if c[0]==1]
        if sorted(hand)!=sorted(k for k in keys if k.startswith('hand:')):return
        c=cards[action[3]]
        key=f"hand:{c[2]}:{vocab.name('card',int(c[4]))}"
        if key not in hand or action[4]<0:return
        foe=frame.frame.table(Table.CREATURES)[action[4]]
        name=vocab.name('monster',int(foe[3]))
        foes=[k for k in keys if k.startswith('enemy:')]
        pos=int(foe[2])
        if 0<=pos<len(foes) and foes[pos].endswith(f":{name}:{foe[4]}"):
            return key+' '+foes[pos]
    if frame.verb=='SELECT_CARD' and frame.action[2]==Table.CARDS:
        card=frame.frame.table(Table.CARDS)[frame.action[3]]
        name=vocab.name('card',int(card[4]))
        visible=[k for k in keys if k.startswith('hand:') and k.endswith(':'+name)]
        if len(visible)==1 and not any(k.startswith('NEndTurnButton:') for k in keys):return visible[0]

def main(plan):
    seeds=plan.read_text().split()
    boundary='teacher-'+plan.stem.split('-')[1]
    attempts=set()
    seen=time.monotonic()
    while time.monotonic()-seen<100:
        try:
            time.sleep(2)
            flag=DATA/'teacher.active'
            if (DATA/'teacher.stop').exists():return
            if not flag.exists():continue
            d=DATA/flag.read_text().strip()
            if d.name<boundary or not (d/'verify').exists():continue
            if (d/'started').read_text().strip() not in seeds:return
            if time.time()-flag.stat().st_mtime>45:continue
            seen=time.monotonic()
            if any((d/f).exists() for f in ('pending','request','ended','terminal.png')):continue
            path=max(d.glob('*.decision'),default=None)
            if not path or path.with_suffix('.cmd').exists():continue
            latest=max([path.stat().st_mtime]+[p.stat().st_mtime for p in d.glob('*.ack')])
            if time.time()-latest<20:continue
            lines=(d/'state').read_text().splitlines()
            frame=decode(json.loads(path.read_bytes()))
            cmd=choose(frame,lines)
            key=(path,cmd)
            if key in attempts:continue
            attempts.add(key)
            print(d.name,path.stem,frame.verb,cmd,flush=True)
            if not cmd:continue
            if path!=max(d.glob('*.decision')) or path.with_suffix('.cmd').exists():continue
            if (d/'request').exists() or (d/'pending').exists():continue
            submit(d,path,cmd,'recovery_mouse',frame.floor)
        except (OSError,ValueError,IndexError,KeyError) as e:print(repr(e),flush=True)
if __name__=='__main__':main(DATA/sys.argv[1])
