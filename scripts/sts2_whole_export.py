"""Audit an uninterrupted recorded episode against the public journal."""
import csv
import json
import struct
from collections import Counter
from pathlib import Path
from sts2_mouse_dataset import resample
from sts2_whole import journal, session, source


def check(ok, message):
    if not ok:
        raise ValueError(message)


def trajectory(path, targets, before):
    with path.open(encoding="utf8") as f:
        raw=list(csv.reader(f))
    points=[]
    for stamp, kind, px, py, mask in raw:
        x,y=float(px)/1920,float(py)/1080
        check(0<=x<=1 and 0<=y<=1,path)
        points.append([(int(stamp)-int(raw[0][0]))/1000,x,y,int(mask),kind])
        if kind=="up":
            break
    check([p[-1] for p in points if p[-1]!="move"]==["down","up"],path)
    down=next(i for i,p in enumerate(points) if p[-1]=="down")
    check(all(p[3]==int(down<=i<len(points)-1) for i,p in enumerate(points)),path)
    coords={r.split()[0]:list(map(int,r.split()[1:])) for r in before[1:]}
    for k,pt in [(targets[0],points[down]),(targets[-1],points[-1])]:
        x,y=coords[k]
        check(abs(pt[1]*1920-x)<2 and abs(pt[2]*1080-y)<2,(path,k,x,y,pt))
    return points


def export():
    check(journal[0]["t"]=="header" and journal[-1]["is_game_over"],"missing terminal")
    rooms=[r for r in journal if r["t"]=="room"]
    combat=iter(r for r in journal if (r["t"]=="play" and not r.get("auto") and not r.get("play_index"))
                or r["t"]=="end_turn" and r["side"]=="player")
    actions=[]
    excluded={}
    end=None
    for cmd in sorted(session.glob("*.cmd")):
        key=cmd.stem
        targets=cmd.read_text().split()
        button=targets[0]
        lines=cmd.with_suffix(".before").read_text().splitlines()
        _,floor,room,life,gold,turn,energy,block=lines[0].split()
        floor=int(floor)
        if button=="finish":
            end=key
            check(int(life)==journal[-1]["hp"] and floor==journal[-1]["floors"],lines[0])
            continue
        if session.name=="whole-639330945132264643" and key in {"094","095","097","098"}:
            excluded[key]="potion popup retry"
            continue
        if button=="snap" or any("Ftue" in x for x in lines):
            excluded[key]="inspection or tutorial"
            continue
        seq=None
        if button.startswith(("hand:","NEndTurnButton")):
            r=next(combat)
            check(r["floor"]==floor and r.get("turn",r.get("round"))==int(turn),key)
            seq=r["s"]
            if r["t"]=="play":
                check(button.endswith(":"+r["id"]),key)
                if "target_cid" in r:
                    foes=next(a["enemies"] for a in journal if a["t"]=="combat_start" and a["floor"]==floor)
                    foes=foes+[a for a in journal[:seq] if a["t"]=="spawn" and a.get("side")=="enemy" and a["floor"]==floor]
                    enemy=next(e for e in foes if e["cid"]==r["target_cid"])
                    i=enemy.get("i",foes.index(enemy))
                    check(targets[1].startswith(f"enemy:{i+1}:{enemy['id']}:"),key)
                else:
                    check(targets[1]=="playzone",key)
            else:
                check(button.startswith("NEndTurnButton"),key)
        elif button.startswith("map:"):
            check(button=="map:"+rooms[floor]["coord"],key)
            seq=rooms[floor]["s"]
        png=cmd.with_suffix(".png")
        with png.open("rb") as f:
            check(struct.unpack(">II",f.read(24)[16:])==(1920,1080),key)
        pts=trajectory(cmd.with_suffix(".csv"),targets,lines)
        xy,pressed=resample(pts)
        actions.append(dict(run=source,seed=journal[0]["seed"],step=key,source_s=seq,
            floor=floor,room=room,image=png.name,raw=key+".csv",controls=targets,
            source="synthetic_godot_input",trajectory=pts,xy=xy,pressed=pressed,
            duration_ms=pts[-1][0],cursor_start=pts[0][1:3]))

    check(end and next(combat,None) is None,"incomplete combat")
    check(sorted(set(x["floor"] for x in actions))==[r["floor"] for r in rooms],"missing room")
    check(sum(x["controls"][0].startswith("map:") for x in actions)==len(rooms)-1,"map")
    missing=[]
    if session.name=="whole-639330945132264643":
        missing.append("Skill potion use confirmed via window, mouse event missing")
    else:
        check(sum("UseButton" in x["controls"][0] for x in actions)==sum(x["t"]=="potion_start" for x in journal),"potion")
    report=dict(run=source,terminal=journal[-1]["terminal_reason"],terminal_frame=end+".png",
                floors=len(rooms),fights=sum(r["t"]=="combat_end" for r in journal),
                samples=len(actions),points=sum(len(x["trajectory"]) for x in actions),
                rooms=Counter(x["room"] for x in actions),excluded=excluded,missing=missing)
    (session/"episode.jsonl").write_text("".join(json.dumps(r)+"\n" for r in actions),encoding="utf8")
    (session/"audit.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(report)


if __name__=="__main__":
    export()
