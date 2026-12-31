"""Conservative student roll-ins. Only teacher corrections can become labels."""
import json,time
from dataclasses import replace
import numpy as np
from sts2_decision import decode,Verb
from sts2_execution import resolve
from sts2_mouse_queue import atomic


def match(action,lines,teacher):
    from sts2_mouse_infer import decode as gesture
    events=gesture(action,(0,0,1920,1080))['events']
    edges=[e for e in events if e['kind']!='move']
    if len(edges)!=2:return None
    pts=np.array([[e['x'],e['y']] for e in edges])
    if min(pts[:,1])<130 or np.linalg.norm(pts[1]-pts[0])<200:return None
    xy={k:(int(x),int(y)) for k,x,y in map(str.split,lines[1:])}
    commands=set()
    for a in teacher.frame.actions:
        if a[0]!=Verb.PLAY_CARD:continue
        cmd=resolve(replace(teacher,action=a,verb='PLAY_CARD'),lines)
        if cmd and np.linalg.norm(pts-np.array([xy[k] for k in cmd.split()]),axis=1).max()<=55:
            commands.add(cmd)
    return commands.pop() if len(commands)==1 else None


class RollIn:
    def __init__(self):
        from sts2_unified import predictor
        self.predict=predictor('supervised')
        self.count=0

    def choose(self,f,lines,cmd):
        self.count+=1
        if self.count%4 or f.with_suffix('.rollin').exists():return
        d=f.parent
        atomic(d/'preview.request',f.stem)
        until=time.monotonic()+2
        while time.monotonic()<until:
            if (d/'preview.ready').exists() and (d/'preview.ready').read_text()==f.stem:break
            time.sleep(.05)
        else:return
        a=self.predict(d/'preview.jpg')
        teacher=decode(json.loads(f.read_bytes()))
        candidate=match(a,lines,teacher)
        if (d/'state').read_text().splitlines()!=lines or (d.parent/'teacher.stop').exists():return
        if candidate==cmd:candidate=None
        atomic(f.with_suffix('.rollin'),json.dumps(dict(student=a.tolist(),teacher=cmd,executed_candidate=candidate)))
        return candidate
