"""Time the game handshake from local receipts. No plugin commands or images."""
import json,time,statistics
from collections import defaultdict,deque
from pathlib import Path
from sts2_online_env import OUT,RUN,read,write

def measure(folder,i):
    p=folder/f'{i:07}'
    req=read(p.with_suffix('.cmd'))
    if req['kind']!='act':return
    env=read(p.with_suffix('.env'))
    prev=read(folder/f'{i-1:07}.env')
    path=req['action']
    down=next(pt for pt in path if pt[2]>.5)
    label='drag' if down[1]-path[-1][1]>.2 else 'click'
    if label=='drag' and req.get('fastDrag'):label='fast_drag'
    if label=='click' and 'NEndTurnButton:' in prev['signature'] and .84<down[0]<.95 and .76<down[1]<.9:
        label='boost_turn' if env.get('boosted') else 'end_turn'
    elapsed=(p.with_suffix('.ready').stat().st_mtime_ns-p.with_suffix('.cmd').stat().st_mtime_ns)/1e6
    return dict(index=i,kind=label,ms=round(elapsed),settle=env['settleMs'],polls=env['polls'],
        frame_rejected=env.get('stale',False),unchanged=env['signature']==prev['signature'],
        previous_floor=prev['floor'],boosted=env.get('boosted',False),
        valid_sequence=(req['after']==prev['seq']==i-1 and env['seq']==i and prev['readyForCommand']),
        floor=env['floor'],terminal=env['dead'] or env['complete'])

def summary(rows):
    groups=defaultdict(list)
    for r in rows:groups[r['kind']].append(r)
    out={}
    for key,rs in groups.items():
        ok=[r for r in rs if not r['frame_rejected']]
        out[key]=dict(total=len(rs),rejected=len(rs)-len(ok),mismatch=sum(not r['valid_sequence'] for r in rs),
            unchanged=sum(r['unchanged'] for r in ok),median_ms=statistics.median(r['ms'] for r in ok) if ok else None,
            median_settle=statistics.median(r['settle'] for r in ok) if ok else None)
    return out

def follow():
    token=read(OUT/'live.json')['session']
    if not (len(token)==32 and all(c in '0123456789abcdef' for c in token)):raise ValueError(token)
    folder=RUN/token
    rows=deque(maxlen=512)
    last=0
    while not (folder/'done').exists() and not (OUT/'pause').exists():
        info=read(OUT/'live.json')
        if info['session']!=token or info['phase'] in ('error','paused') or time.time()-info['time']>240:break
        prev=last
        for path in sorted(folder.glob('*.ready')):
            i=int(path.stem)
            if i<=last:continue
            try:
                r=measure(folder,i)
                if r:rows.append(r)
            except FileNotFoundError:pass
            last=i
        if last!=prev:write(OUT/'protocol-audit.json',dict(session=token,summary=summary(rows),recent=list(rows)))
        time.sleep(2)
if __name__=='__main__':follow()
