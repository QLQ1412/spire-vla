"""Audit completed screenshot-only pilots using game receipts and diagnostic logs."""
import csv
import json
import statistics
from collections import Counter
from sts2_mouse_queue import DATA,atomic


def analyze(folder):
    rows = []
    floors={}
    for path in sorted(folder.glob('*.state')):
        lines = path.read_text().splitlines()
        header = lines[0].split()
        floor=int(header[1])
        level=floors.setdefault(floor,dict(room=header[2],first=path.stem,initial_hp=int(header[3]),
                                           initial_gold=int(header[4]),actions=0,rounds=0))
        level.update(last=path.stem,last_hp=int(header[3]),last_gold=int(header[4]),
                     rounds=max(level['rounds'],int(header[5])))
        level['actions']+=int(path.with_suffix('.ack').exists())
        keys = sorted(s.split()[0] for s in lines[1:])
        if any(k.startswith('enemy:') for k in keys):
            keys = [k for k in keys if k.startswith(('hand:','enemy:'))]
        if not path.with_suffix('.wait').exists():
            rows.append((int(path.stem),int(header[1]),int(header[5]),(lines[0],tuple(keys))))
    unchanged = longest = 0
    would_stop = None
    for i,new in enumerate(rows[1:],1):
        unchanged = unchanged+1 if any(new[3]==old[3] for old in rows[max(0,i-2):i]) else 0
        longest = max(unchanged,longest)
        if unchanged>=6 and would_stop is None:
            would_stop = new[0]
    latency = []
    kinds=Counter()
    deviations=[]
    bad_clicks=0
    max_hold=0.
    durations=[]
    hover=Counter()
    for ack in sorted(folder.glob('*.ack')):
        data = json.loads(ack.with_suffix('.json').read_bytes())
        latency.append(data['latency_ms'])
        with ack.with_suffix('.csv').open() as f:
            edges = [s for s in csv.reader(f) if s[1] in ('down','up')]
        expected = [e for e in data['events'] if e['kind'] in ('down','up')]
        if [s[1] for s in edges]!=['down','up'] or len(expected)!=2:
            raise ValueError(f'Unexpected mouse transition {ack}')
        durations.append((int(edges[1][0])-int(edges[0][0]))/1000)
        info=ack.with_suffix('.hover')
        if info.exists():
            for line in info.read_text(encoding='utf8').splitlines():
                control=line.split(') ',1)[-1].strip().split()
                hover[control[0] if control else 'none']+=1
        for event,target in zip(edges,expected):
            deviations.append(max(abs(float(event[i])-target[key]) for i,key in [(2,'x'),(3,'y')]))
            if deviations[-1]>2:
                raise ValueError(f'Input differed from model {ack}')
        start=expected[0]
        distance=lambda e:((e['x']-start['x'])**2+(e['y']-start['y'])**2)**.5
        held=max(distance(e) for e in data['events'] if e['left'] or e['kind']=='up')
        kinds['drag' if held>200 else 'click']+=1
        if held<=200:
            max_hold=max(max_hold,held)
            bad_clicks+=int(held>10)
    reason=(folder/'ended').read_text().strip() if (folder/'ended').exists() else 'interrupted'
    waits=[json.loads(p.with_suffix('.json').read_bytes()) for p in folder.glob('*.wait')]
    terminal=folder/'terminal.txt'
    blanks=sum(not p.with_suffix('.png').exists() for p in folder.glob('[0-9]*.state'))
    return dict(seed=folder.name,reason=reason,gestures=len(latency),floors=floors,types=kinds,
                missing_frames=blanks,
                terminal=terminal.read_text().strip() if terminal.exists() else None,
                redraws=sum(bool(w.get('redraw')) for w in waits),
                animation_waits=sum(bool(w.get('animation')) for w in waits),
                hover=hover,median_hold_ms=statistics.median(durations) if durations else None,
                p95_inference_ms=sorted(latency)[int(.95*len(latency))] if latency else None,
                visual_waits=len(list(folder.glob('*.wait'))),
                click_moved_over_10px=bad_clicks,max_click_motion_px=round(max_hold,2),
                max_input_error_px=round(max(deviations,default=0),3),
                highest_floor=max((r[1] for r in rows),default=0),highest_round=max((r[2] for r in rows),default=0),
                median_inference_ms=statistics.median(latency) if latency else None,
                consecutive_unchanged=longest,updated_guard_stop_step=would_stop)


def markdown(batches):
    folder=DATA.parents[1]/'outputs/sts2-grounded'
    folder.mkdir(exist_ok=True,parents=True)
    out=['# 第一幕实机记录','',
         '仅汇总已结束的批次。最高层按最后观察到的楼层计算，到达某层不代表完成该层。按下和松开回执只表示游戏收到鼠标事件。延迟统计包含单帧解码和预测，不含轨迹播放、等待或游戏动画。','',
         '| 策略 | 种子 | 最高层 | 停止原因 | 动作 | 等待 | 推理中位数 / P95 毫秒 | 证据 |',
         '| --- | --- | ---: | --- | ---: | ---: | ---: | --- |']
    reasons={'gameover':'游戏结束','unchanged':'无进展或循环','limit':'测试上限','act1_complete':'第一幕完成',
             'interrupted':'中断','visual_timeout':'画面等待超时','blank_timeout':'空白画面超时'}
    for batch in reversed(batches):
        for r in batch['runs']:
            d=DATA/'flow-pilot'/batch['batch']/r['seed']
            img=d/'terminal.png'
            if not img.exists():img=max(d.glob('[0-9]*.png'),default=None)
            evidence=f'[画面](../../{img.relative_to(DATA.parents[1]).as_posix()})' if img else '无'
            timing=f"{r['median_inference_ms']:.0f} / {r['p95_inference_ms']:.0f}" if r['gestures'] else '无'
            note=f"（缺帧 {r['missing_frames']}）" if r['missing_frames'] else ''
            out.append(f"| {batch['model']} | {r['seed']} | {r['highest_floor']} | "
                       f"{reasons.get(r['reason'],r['reason'])}{note} | {r['gestures']} | {r['visual_waits']} | {timing} | {evidence} |")
    atomic(folder/'PILOTS.md','\n'.join(out)+'\n')


def main():
    batches = []
    for batch in sorted((DATA/'flow-pilot').glob('batch-*')):
        if not ((batch/'done').exists() or (batch/'error.log').exists()):
            continue
        metadata = json.loads((batch/'settings.json').read_bytes())
        results = [analyze(d) for d in sorted(batch.iterdir()) if d.is_dir()]
        record = dict(batch=batch.name,model=metadata['model'],extended=metadata.get('extended',False),
                      complete=(batch/'done').exists(),runs=results)
        batches.append(record)
        print(metadata['model'],[(r['highest_floor'],r['highest_round'],r['gestures'],
                                 r['updated_guard_stop_step']) for r in results])
    atomic(DATA/'flow-pilot/report.json',json.dumps(batches,indent=2))
    markdown(batches)


if __name__=='__main__':
    main()
