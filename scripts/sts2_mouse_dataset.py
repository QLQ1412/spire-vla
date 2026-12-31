"""Merge accepted fights, deduplicate by seed and export fixed-size action targets."""
import bisect
import collections
import json
import sys
from pathlib import Path
from sts2_mouse_export import export


def resample(points, count=32):
    times = [p[0] for p in points]
    xy, pressed = [], []
    for k in range(count):
        t = times[-1] if k == count-1 else times[-1]*k/(count-1)
        i = max(0, bisect.bisect_right(times,t)-1)
        a, b = points[i], points[min(i+1,len(points)-1)]
        u = (t-a[0])/(b[0]-a[0]) if b[0]>a[0] else 0
        xy.append([round(a[d]+u*(b[d]-a[d]),7) for d in [1,2]])
        pressed.append(a[3])
    if not any(pressed) or pressed[-1] or pressed[0]:
        raise ValueError("button interval lost")
    return xy, pressed


def build(folders):
    folders = [f.resolve() for f in folders]
    root = folders[0].parent
    by_seed = {}
    for folder in folders:
        if folder.parent != root:
            raise ValueError("use sibling batch directories")
        export(folder)
        grouped = collections.defaultdict(list)
        for line in (folder/"mouse.jsonl").read_bytes().splitlines():
            r = json.loads(line)
            for key in ["image","raw"]:
                r[key] = folder.name+"/"+r[key]
            r["xy"], r["pressed"] = resample(r["trajectory"])
            r["duration_ms"] = r["trajectory"][-1][0]
            grouped[r["seed"]].append(r)
        for seed, rows in grouped.items():
            if len(rows) >= len(by_seed.get(seed, [])):
                by_seed[seed] = rows
    rows = [r for chunk in by_seed.values() for r in chunk]
    if not rows:
        raise ValueError("no valid data")
    for r in rows:
        r["split"] = "validation" if r["seed"]=="CR72U7LADUH4" else "train"
    (root/"mouse-dataset.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows),encoding="utf8")
    viewer = """<!doctype html><html lang=zh-CN><meta charset=utf-8>
<title>杀戮尖塔 2 · 合成鼠标轨迹</title>
<style>body{max-width:1160px;margin:2vh auto;background:#101921;color:#edeee7;font:16px system-ui}
header,footer{display:flex;align-items:center;gap:14px;padding:10px}strong{margin-right:auto}
button{background:#274453;color:white;border:0;border-radius:6px;padding:9px 16px}
main{position:relative}img,svg{width:100%;display:block}svg{position:absolute;inset:0}input{flex:1}
small{color:#9fc5d0}</style>
<header><strong>杀戮尖塔 2　/　合成鼠标轨迹</strong><small>青色移动　橙色按住　白圈按下与释放</small>
<button id=prev>上一条</button><button id=next>下一条</button></header>
<main><img id=frame><svg id=track viewBox="0 0 1920 1080"></svg></main>
<footer><span id=label></span><input id=slider type=range min=0 value=0><span id=number></span></footer>
<script>const rows=DATA;slider.max=rows.length-1;
function show(i){i=(i+rows.length)%rows.length;slider.value=i;let r=rows[i],p=r.trajectory;
frame.src=r.image;track.innerHTML=p.map(([t,x,y,b,e],j)=>{
let a=p[Math.max(0,j-1)];return '<line stroke-width="5" stroke="'+(a[3]?'#ffa23b':'#48efff')+'" x1="'+a[1]*1920+'" y1="'+a[2]*1080+'" x2="'+x*1920+'" y2="'+y*1080+'"/>'+(e=='move'?'':'<circle fill="none" stroke="#fff" stroke-width="4" r="14" cx="'+x*1920+'" cy="'+y*1080+'"/>')}).join('');
label.textContent=r.seed+'　#'+r.s+'　'+r.action.card+'　'+Math.round(r.duration_ms)+' ms';number.textContent=(i+1)+' / '+rows.length}
prev.onclick=()=>show(+slider.value-1);next.onclick=()=>show(+slider.value+1);slider.oninput=()=>show(+slider.value);
document.onkeydown=e=>{if(e.key=='ArrowRight'||e.key=='ArrowLeft'){e.preventDefault();show(+slider.value+(e.key=='ArrowRight'?1:-1))}};show(0)</script></html>"""
    (root/"mouse-review.html").write_text(viewer.replace("DATA",json.dumps(rows).replace("<","\\u003c")),encoding="utf8")
    print(len(by_seed),"seeds",len(rows),"samples",sum(len(r["trajectory"]) for r in rows),"points",
          collections.Counter(r["split"] for r in rows),collections.Counter(r["action"]["card"] for r in rows))


if __name__ == "__main__":
    build([Path(x) for x in sys.argv[1:]])
