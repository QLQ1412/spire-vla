"""Build a self-contained offline UI with relative links to the original screenshots."""
import argparse
import json
import os
from pathlib import Path
from urllib.parse import quote

import numpy as np

from sts2_flow_eval import DATA, atomic, events, measure, seeds, split


def pack(action, size):
    a = np.asarray(action, dtype=float)
    xy = np.round(a[:, :2].clip(0, 1) * size, 2)
    held = a[:, 2] >= .5
    ms = np.round(a[:, 3].clip(min=0).cumsum() * 1000, 1)
    return dict(points=xy.tolist(), held=held.astype(int).tolist(), ms=ms.tolist(),
                edges=list(map(int, events(held) or ())))


def records(predictions, references, directory):
    indexed = {row["image"]: row["action"] for row in references}
    if len(indexed) != len(references):
        raise ValueError("Duplicate reference image")
    seen = set()
    rows = []
    root = DATA.resolve()
    for prediction in predictions:
        key = prediction["image"]
        if key not in indexed or key in seen:
            raise ValueError(f"Unexpected or duplicate prediction image: {key!r}")
        seen.add(key)
        image = (root / key).resolve(strict=True)
        if image.parent.parent != root or image.suffix.lower() != ".png":
            raise ValueError(f"Invalid screenshot location: {key!r}")
        url = quote(Path(os.path.relpath(image, directory)).as_posix(), safe="/")
        controls = image.with_suffix(".cmd").read_text(encoding="utf8").split()[1:]
        size = list(map(int, image.with_suffix(".meta").read_text().split()[1:3]))
        if len(controls) not in (1, 2) or len(size) != 2 or min(size) < 1:
            raise ValueError(f"Invalid capture metadata: {key}")
        target, action = indexed[key], prediction["action"]
        metrics = measure(target, action, size)
        rows.append(dict(url=url, image=key, size=size, seed=next(iter(seeds([prediction]))),
                         kind="拖动" if len(controls) == 2 else "点击", command=" → ".join(controls),
                         demo=pack(target, size), pred=pack(action, size),
                         metrics={k: v.item() if isinstance(v, np.generic) else v for k, v in metrics.items()}))
    if not rows:
        raise ValueError("Empty prediction file")
    return rows


def render(rows, test=False):
    payload = json.dumps(rows, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return PAGE.replace("__SPLIT__", "独立测试集" if test else "冻结验证集").replace(
        "__ROWS__", payload.replace("<", r"\u003c"))


PAGE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self' file:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>鼠标轨迹复核 · 第一幕</title>
<style>
:root{color-scheme:dark;--ink:#edf1f7;--sub:#a7b4c7;--edge:#303948;--demo:#46eadb;--pred:#ffb354}
*{box-sizing:border-box}
body{margin:0 auto;padding:26px clamp(14px,3vw,60px);max-width:1780px;background:#0d1119;color:var(--ink);font:14px/1.55 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
header,nav,.bar,.legend,.line{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header,.bar,.line{justify-content:space-between}
h1{font-size:23px;letter-spacing:1px;margin:0}small,.muted,footer{color:var(--sub);font-size:13px}
label{cursor:pointer;display:inline-flex;align-items:center;gap:6px}
button,select{font:inherit;color:var(--ink);background:#1a2230;border:1px solid var(--edge);border-radius:8px;padding:7px 12px;cursor:pointer}
button:disabled{opacity:.35;cursor:default}
button:enabled:hover,select:hover{border-color:var(--demo)}
nav{margin:18px 0}
#totals{margin-left:auto;color:var(--sub)}
main{display:grid;grid-template-columns:minmax(0,1fr) 310px;gap:16px;align-items:start}
figure,aside{margin:0;border:1px solid var(--edge);border-radius:14px;background:#141b26;overflow:hidden}
.bar,aside{padding:16px}
.legend{gap:14px}.demo{color:var(--demo);accent-color:var(--demo)}.pred{color:var(--pred);accent-color:var(--pred)}
#stage{position:relative;background:#080a10}
#stage img,svg{position:absolute;inset:0;width:100%;height:100%}
svg{pointer-events:none;filter:drop-shadow(0 1px 2px #000)}
#warning{position:absolute;top:45%;width:100%;text-align:center;background:#321718;color:#ffad96;padding:8px}
#file{font:12px monospace;overflow-wrap:anywhere;color:var(--sub);text-decoration:none}
#file:hover{text-decoration:underline}
#verdict{padding:3px 10px;border-radius:20px;background:#242d3d}
#command{font-family:monospace;overflow-wrap:anywhere;margin:10px 0 16px}
.stats{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin:16px 0}
.stats div{background:#0e1521;border-radius:9px;padding:10px;color:var(--sub);font-size:12px}
.stats b{display:block;font-size:18px;color:var(--ink);font-weight:600}
table{width:100%;border-collapse:collapse;text-align:right;font-size:13px}
th,td{padding:8px 0;border-bottom:1px solid var(--edge);font-weight:400}
th:first-child,td:first-child{text-align:left;color:var(--sub)}
.timeline{display:flex;gap:2px;margin:6px 0;height:12px}
.timeline span{flex:1;background:#344053;border-radius:2px}
.timeline span.on{background:currentColor}
#notes{color:#ffc38b;margin-top:12px;font-size:13px}
footer{margin:16px 0}
#empty{text-align:center;padding:60px}
[hidden]{display:none!important}
@media(max-width:940px){main{grid-template-columns:1fr}.stats{grid-template-columns:repeat(4,1fr)}#totals{margin-left:0}}
@media(max-width:560px){.stats{grid-template-columns:repeat(2,1fr)}body{padding:12px}}
</style></head>
<body>
<header><div><small>杀戮尖塔 2　/　第一幕　/　__SPLIT__</small><h1>鼠标轨迹复核</h1></div>
<div class="legend"><button id="prev" aria-label="上一条">←</button><strong id="index"></strong><button id="next" aria-label="下一条">→</button></div></header>
<nav><label>动作<select id="kind"><option value="">全部动作</option><option>点击</option><option>拖动</option></select></label>
<label>种子<select id="seed"><option value="">全部种子</option></select></label>
<label>结果<select id="status"><option value="">全部结果</option><option value="hit">命中</option><option value="miss">未命中（含无效）</option><option value="invalid">按键无效</option></select></label>
<label>半径<select id="radius"><option value="32">32 px</option><option value="64">64 px</option></select></label>
<button id="reset">重置</button><span id="totals"></span></nav>
<div id="empty" hidden>没有符合条件的预测，请调整筛选。</div>
<main id="review">
<figure>
<div class="bar"><div class="legend"><label class="demo"><input id="demo" type="checkbox" checked>示范</label>
<label class="pred"><input id="pred" type="checkbox" checked>预测</label></div>
<small>○ 按下　◇ 释放　┄ 移动　━ 按住</small></div>
<div id="stage"><img id="frame" alt="动作前的游戏截图"><svg id="overlay" aria-hidden="true"></svg>
<div id="warning" hidden>截图读取失败，请检查文件位置。</div></div>
<div class="bar"><a id="file" target="_blank" rel="noopener"></a><small id="resolution"></small></div>
</figure>
<aside><div class="line"><strong id="title"></strong><span id="verdict"></span></div>
<div id="command"></div>
<small>绝对误差</small>
<div class="stats"><div>按下位置<b id="down"></b></div><div>释放位置<b id="up"></b></div>
<div>路径均值<b id="path"></b></div><div>按住时长<b id="hold"></b></div></div>
<table><thead><tr><th>事件</th><th class="demo">示范</th><th class="pred">预测</th></tr></thead><tbody id="events"></tbody></table>
<p class="muted">左键状态 · 32 个采样点</p>
<div class="timeline demo" id="demoBar"></div><div class="timeline pred" id="predBar"></div>
<div id="notes"></div>
</aside></main>
<footer>← → 切换样本，按下与释放都在所选半径内才算命中。坐标按原图像素计算，时刻从轨迹起点算起。几何命中不能证明游戏操作成功。</footer>
<script id="records" type="application/json">__ROWS__</script>
<script>
"use strict";
const $=id=>document.getElementById(id), rows=JSON.parse($("records").textContent);
const text=(id,s)=>$(id).textContent=s;
let filtered=[], position=0;
for(const s of [...new Set(rows.map(r=>r.seed))].sort()) $("seed").add(new Option(s,s));
const hit=r=>r.metrics["both_"+$("radius").value+"px"];
function filter(){
  const candidates=rows.filter(r=>(!$("kind").value||r.kind===$("kind").value)&&(!$("seed").value||r.seed===$("seed").value));
  const n=candidates.filter(hit).length;
  text("totals","动作与种子范围内命中 "+n+" / "+candidates.length+(candidates.length?"　"+(100*n/candidates.length).toFixed(1)+"%":""));
  const mode=$("status").value;
  filtered=candidates.filter(r=>!mode||(mode==="hit"?hit(r):mode==="miss"?!hit(r):!r.metrics.valid));
  position=0; show();
}
function draw(){
  const r=filtered[position]; if(!r)return;
  const [w,h]=r.size, scale=w/1100;
  $("overlay").setAttribute("viewBox","0 0 "+w+" "+h);
  let markup="";
  for(const key of ["demo","pred"]){
    if(!$(key).checked)continue;
    const a=r[key], p=a.points, demo=key==="demo", unit=scale*(demo?1.25:.83);
    markup+='<g fill="none" stroke="var(--'+key+')" stroke-width="'+(2.6*unit)+'" stroke-linecap="round" stroke-linejoin="round">';
    markup+='<polyline points="'+p.join(" ")+'" stroke-dasharray="'+(5*unit)+' '+(4*unit)+'"/>';
    for(let i=1;i<p.length;i++)if(a.held[i-1])markup+='<path d="M'+p[i-1]+' L'+p[i]+'"/>';
    for(let i=1;i<p.length;i++){
      if(a.held[i]===a.held[i-1])continue;
      const [x,y]=p[i], d=12*unit;
      markup+=a.held[i]?'<circle cx="'+x+'" cy="'+y+'" r="'+(7*unit)+'"/>':
        '<path d="M'+x+' '+(y-d)+' L'+(x+d)+' '+y+' '+x+' '+(y+d)+' '+(x-d)+' '+y+' Z"/>';
    }
    markup+="</g>";
  }
  $("overlay").innerHTML=markup;
}
function show(){
  const r=filtered[position];
  $("empty").hidden=!!r; $("review").hidden=!r;
  text("index",(r?position+1:0)+" / "+filtered.length);
  $("prev").disabled=position===0; $("next").disabled=position+1>=filtered.length;
  if(!r)return;
  const m=r.metrics;
  $("stage").style.aspectRatio=r.size.join(" / ");
  $("warning").hidden=true;
  $("frame").src=r.url; $("file").href=r.url;
  text("file",r.image); text("resolution",r.size.join(" × "));
  text("title",r.kind+" · "+r.seed); text("command",r.command);
  text("verdict",!m.valid?"按键无效":hit(r)?"命中":"未命中");
  $("verdict").className=hit(r)?"demo":"pred";
  const fmt=(v,u)=>v===undefined?"—":v.toFixed(1)+" "+u;
  text("down",fmt(m.down_px,"px")); text("up",fmt(m.up_px,"px"));
  text("path",fmt(m.path_px,"px")); text("hold",fmt(m.hold_ms,"ms"));
  function value(a,i){
    const j=a.edges[i%2];
    if(j===undefined)return "—";
    return i<2?a.points[j].map(Math.round).join(", "):Math.round(a.ms[j])+" ms";
  }
  $("events").innerHTML=["按下坐标","释放坐标","按下时刻","释放时刻"].map((name,i)=>
    "<tr><td>"+name+"</td><td>"+value(r.demo,i)+"</td><td>"+value(r.pred,i)+"</td></tr>").join("");
  for(const key of ["demo","pred"]) $(key+"Bar").innerHTML=r[key].held.map((b,i)=>
    '<span class="'+(b?"on":"")+'" title="第 '+(i+1)+' 点 · '+(b?"按住":"松开")+'"></span>').join("");
  text("notes",[!m.valid?"按键序列必须从松开开始并仅按下、释放各一次。":"",
    m.offscreen_fraction?"越界坐标已限制到图内。":"",
    m.negative_dt_fraction?"负时间间隔按零计算。":""].join(""));
  draw();
}
function move(delta){if(filtered[position+delta]){position+=delta;show()}}
$("frame").onerror=()=>{$("warning").hidden=false};
$("frame").onload=()=>{$("warning").hidden=true};
$("prev").onclick=()=>move(-1); $("next").onclick=()=>move(1);
for(const key of ["seed","kind","status","radius"])$(key).onchange=filter;
for(const key of ["demo","pred"])$(key).onchange=draw;
$("reset").onclick=()=>{
  for(const key of ["seed","kind","status","radius"])$(key).selectedIndex=0;
  $("demo").checked=$("pred").checked=true;filter();
};
document.addEventListener("keydown",e=>{
  if(e.target.tagName==="SELECT"||e.ctrlKey||e.altKey||e.metaKey)return;
  if(e.key==="ArrowLeft"||e.key==="ArrowRight"){e.preventDefault();move(e.key==="ArrowLeft"?-1:1)}
});
filter();
</script></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--test-manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.suffix.lower() != ".html" or any(
            path and output == path.resolve() for path in (args.predictions, args.test_manifest)):
        parser.error("Choose a separate .html output file")
    refs = split("val")
    if args.test_manifest:
        test = list(map(json.loads, args.test_manifest.read_bytes().splitlines()))
        if seeds(test) & (seeds(split("train")) | seeds(refs)):
            raise ValueError("Test seeds overlap train or validation")
        refs = test
    with args.predictions.open(encoding="utf-8-sig") as f:
        rows = records(map(json.loads, f), refs, output.parent)
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic(output, render(rows, bool(args.test_manifest)))
    print(f"{len(rows)} / {len(refs)} predictions matched. {output}")


if __name__ == "__main__":
    main()
