"""Read-only diagnostics on current policy, retained observations and completed groups."""
import json,statistics,time,os
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import torch
from sts2_online_env import OUT,write
from sts2_threat import Threat,ROOT
from sts2_turn_fit import auc
from sts2_online_rank import unpack
from sts2_online_policy import LAB,Delta,sha
from sts2_visual_margin import MemoryRank

@torch.no_grad()
def retention(live):
    anchor=OUT/'verified9.pt'
    if not anchor.is_file():return {}
    prev=torch.load(anchor,map_location='cpu',weights_only=True)
    if prev['config']!=live['config']:return dict(skipped='model family changed')
    trace=unpack(prev['state']['last_combat']['greedy'])[0]
    mem=MemoryRank(live['state'].get('accepted_visual'))
    model=Delta().eval()
    model.load_state_dict(live['head'])
    for h,f,p,_,_ in trace:mem(h,f,p,model(h,f))
    result=dict(source_group=9,frames=len(trace),switches=list(mem.switches))
    replay=[]
    for path in sorted((OUT/'paired-drags').glob('*.pt')):
        sample=torch.load(path,map_location='cpu',weights_only=True)
        h,f,p=(sample[k] for k in ('visual','candidates','prior'))
        mem.reset()
        delta=model(h,f)
        a=int((p+delta).argmax())
        b=int((mem(h,f,p,delta)+delta).argmax())
        replay.append(dict(group=sample['group'],accepted=sample['verified_twice'],
            baseline=a,chosen=b,switched=a!=b,selected_alternative=b==sample['alternative']))
    result['replayed']=replay
    for split in ['val','test']:
        path=LAB/'bbm'/(split+'.pt')
        if not path.exists():continue
        cache=torch.load(path,map_location='cpu',weights_only=True)
        if cache['manifest']!=sha(LAB.parent/f'act1-{split}.jsonl'):continue
        changes=frames=0
        for row in cache['data'].values():
            if row is None:continue
            h,f,p,_=row
            mem.reset()
            mem(h,f,p,model(h,f))
            changes+=mem.changed
            frames+=1
        result[split]=dict(frames=frames,changes=changes)
    return result

def audit_turns():
    records=[]
    for f in sorted((OUT/'turns').glob('*.npz')):
        with np.load(f,allow_pickle=False) as a:
            row=json.loads(str(a['info']))
            records.append((row,a['image']))
    if not records:return dict(samples=0)
    net=Threat().eval()
    net.load_state_dict(torch.load(ROOT/'threat.pt',map_location='cpu',weights_only=True))
    x=torch.from_numpy(np.stack([x for _,x in records]))
    xy=torch.tensor([t['xy'] for t,_ in records])[:,None]
    loss=torch.tensor([t['loss'] for t,_ in records]).float()
    with torch.no_grad():
        prob,hp=[torch.cat(a).flatten() for a in zip(*(net.estimate(net(b,p)) for b,p in zip(x.split(48),xy.split(48))))]
    comparison={}
    selected=ROOT/'trials/selection.json'
    if selected.is_file():
        from sts2_risk_select import predict,load,metrics
        names=json.loads(selected.read_bytes())['members']
        estimate=torch.stack([predict(load(n,'cpu'),x,xy[:,0]) for n in names]).mean(0)
        comparison['ensemble']=metrics(estimate,loss)
    return dict(samples=len(records),seeds=len(set(r['seed'] for r,_ in records)),**comparison,
        took_damage=int((loss>0).sum()),observed=float(loss.mean()),predicted=float(hp.mean()),
        mae=float((hp-loss).abs().mean()),auc=auc(prob,(loss>0).float()))

def paired_observation(s):
    """One frozen vision input and two observed returns. Never feed to PPO replay."""
    row=s.get('last_verify') or {}
    info=row.get('proposal') or {}
    if (info.get('source')!='risk_probe' or not row.get('matched_state') or row.get('same_next_turn')
        or row.get('replayed') is None or len(row.get('switches',[]))!=1
        or row.get('paired') not in ('better','worse','equal')):return None
    change=row['switches'][0]
    if change['step']!=1 or not s.get('last_verify_rows'):return None
    base,probe=row['baseline'],row['after']
    if not all(r['reason'] in ('map_return','act1_complete','death') for r in (base,probe)):return None
    if any(base[k]!=probe[k] for k in ('floor','entry','hp_in')):return None
    h,f,p,_,a=unpack(s['last_verify_rows'])[0][0]
    i,j=change['old'],change['new']
    if int(a)!=j or i==j:return None
    original=p.clone()
    original[0,j]-=change['boost']
    if min(original[0,i],original[0,j])<=-100:return None
    return dict(seed=row['seed'],group=row['group'],node=info.get('node'),floor=row['floor'],turn=info['turn'],
        visual=h.clone(),candidates=f.clone(),prior=original,control=i,alternative=j,
        outcome=row['paired'],turn_gain=info['loss']-row['turn_loss'] if info.get('loss') is not None and row.get('turn_loss') is not None and not row.get('first_pair') else None,
        hp_gain=probe['hp_out']-base['hp_out'],survived=[base['returned'],probe['returned']],
        verified_twice=bool(row.get('adopted') and row.get('first_pair')))

def cache_observation(s):
    record=paired_observation(s)
    if record is None:return
    folder=OUT/'paired-drags'
    folder.mkdir(exist_ok=True)
    # Normal fights between two GRPO updates share their group counter.
    path=folder/(f"main-{record['node']%48:02}.pt" if record['node'] is not None
                 else f"{record['group']%48:02}.pt")
    temp=path.with_suffix(f'.{os.getpid()}.tmp')
    torch.save(record,temp)
    os.replace(temp,path)

def risk_summary(events):
    # A retry with a different visual matcher is a new experiment. Rotated
    # copies of the same record are not new observations.
    unique={}
    for r in events:
        p=r.get('proposal') or {}
        if p.get('source')!='risk_probe':continue
        key=(r['seed'],r['floor'],r['group'],p.get('matcher','standard'),p.get('state'))
        unique[key]=r
    matched=[r for r in unique.values() if r.get('matched_state')]
    methods=defaultdict(Counter)
    for r in unique.values():
        label=r['proposal'].get('matcher','standard')
        methods[label].update(attempts=1,changed=int(bool(r.get('switches'))),
            matched=int(bool(r.get('matched_state'))),adopted=int(bool(r.get('adopted'))))
    completed=[r for r in matched if r['baseline']['returned'] and r['after']['returned']]
    gains=[r['after']['hp_out']-r['baseline']['hp_out'] for r in completed]
    forecasts=[r for r in completed if r['proposal'].get('shadow') and not r.get('same_next_turn')
               and r['after']['hp_out']!=r['baseline']['hp_out']]
    horizon={k:dict(n=len(forecasts),correct=sum(
        (r['after']['hp_out']-r['baseline']['hp_out'])*r['proposal']['shadow'][k]>0
        for r in forecasts)) for k in ('risk','turn','battle','combined')}
    short_term=[r for r in matched if r.get('turn_loss') is not None and r['proposal'].get('loss') is not None and
                r['turn_loss']<r['proposal']['loss'] and not r.get('first_pair')]
    return dict(attempts=len(unique),changed=sum(bool(r.get('switches')) for r in unique.values()),
        matched=len(matched),better=sum(r['paired']=='better' for r in matched),
        near_miss_checks=sum(bool(r.get('near_miss')) for r in unique.values()),
        by_method={k:dict(v) for k,v in methods.items()},horizon=horizon,
        next_turn_checked=sum('same_next_turn' in r for r in matched),
        same_next_turn=sum(bool(r.get('same_next_turn')) for r in matched),
        paired_deaths=sum(r['baseline']['reason']==r['after']['reason']=='death' for r in matched),
        rescued=sum(r['baseline']['reason']=='death' and r['after']['returned'] for r in matched),
        lost=sum(r['baseline']['returned'] and not r['after']['returned'] for r in matched),
        paired_survivors=len(gains),hp_gains=gains,adopted=sum(bool(r['adopted']) for r in matched),
        short_term_improvements=len(short_term),reversals=sum(r['paired']=='worse' for r in short_term))

def main_runs(played):
    """Count contiguous main runs only. No branch, retry or boss film is a win."""
    by_seed=defaultdict(dict)
    for row in played:
        if row.get('event')=='play':by_seed[row['seed']][row['floor']]=row
    results=[]
    for seed,floors in by_seed.items():
        n=max(floors)
        if n<1 or set(floors)!=set(range(1,n+1)):continue
        if any(floors[i]['reason']!='map_return' for i in range(1,n)):continue
        terminal=floors[n]['reason']
        if terminal not in ('death','act1_complete','limit','stuck','invalid'):continue
        fights=[r for r in floors.values() if (r.get('entry') or {}).get('room')=='CombatRoom']
        results.append(dict(seed=seed,floor=n,terminal=terminal,fights=len(fights),
                            net_damage=sum(r['loss'] for r in fights)))
    return dict(finished=len(results),excluded=len(by_seed)-len(results),
        floor17=sum(r['floor']>=17 for r in results),wins=sum(r['terminal']=='act1_complete' for r in results),
        deaths=sum(r['terminal']=='death' for r in results),runs=results)

def summarize():
    live=torch.load(OUT/'state.pt',map_location='cpu',weights_only=True)
    s=live['state']
    cache_observation(s)
    times=defaultdict(list)
    for name in ('timing-v1.json','timings.json'):
        file=OUT/name
        if file.is_file():
            for k,speed,t,floor in json.loads(file.read_bytes()):
                if k=='drag':times[str(speed)].append(t)
    groups=[]
    played=[]
    checks=[]
    for path in sorted(OUT.glob('*.log'),key=lambda p:p.stat().st_mtime):
        for line in path.read_text(encoding='utf-8',errors='replace').splitlines():
            if not line.startswith('{'):continue
            try:r=json.loads(line)
            except json.JSONDecodeError:continue
            if r.get('event')=='group':groups.append(r)
            elif r.get('event')=='play':played.append(r)
            elif r.get('event')=='verify':checks.append(r)
    # Include committed history when log rotation has omitted old entries.
    def unique(entries,kind):
        combined=entries+[r for r in s['history'] if r['event']==kind]
        index={}
        for r in combined:
            key=(r['seed'],r['floor'])
            index.pop(key,None)
            index[key]=r
        return list(index.values())
    played=unique(played,'play')
    groups=unique(groups,'group')
    monitored=[g for g in groups if 'greedy' in g]
    metrics=dict(time=time.time(),nodes=s['nodes'],groups=s['groups'],updates=s['updates'],
        wins=s['completed'],deaths=s['deaths'],failures=s['failures'],last_verified=s.get('last_verify'),
        active_pairs=len(s['accepted_visual'][0]) if s.get('accepted_visual') else 0,
        shadow_pairs=len(s['visual_pairs_v1'][0]) if s.get('visual_pairs_v1') else 0,
        monitored_groups=len(monitored),greedy_frames=sum(g['greedy']['frames'] for g in monitored),
        greedy_changes=sum(g['greedy']['changes'] for g in monitored),
        rank_groups=sum('rank' in g for g in monitored),
        rank_changes=sum(g['rank']['greedy']['changes'] for g in monitored if 'rank' in g),
        max_floor=max((r['floor'] for r in played),default=None),
        camps=[dict(seed=r['seed'],floor=r['floor'],hp_in=r['hp_in'],hp_out=r['hp_out']) for r in played
            if (r.get('entry') or {}).get('room')=='RestSiteRoom'],
        pace={k:dict(count=len(v),median_seconds=statistics.median(v)) for k,v in times.items()})
    metrics['live_risk']=audit_turns()
    metrics['deployment']=s.get('deployment')
    metrics['main_effects']=s.get('main_effects')
    metrics['battle_policy']=bool(s.get('battle_policy'))
    metrics['last_battle_test']=s.get('last_battle_test')
    for name in ('winner-request.json','winner-done.json'):
        if (OUT/name).is_file():
            metrics['winner_trial']=json.loads((OUT/name).read_bytes())
            break
    matches=[g for g in groups if 'matched_states' in g]
    metrics['state_credit']=dict(groups=len(matches),states=sum(g['matched_states'] for g in matches),
        pairs=sum(g['matched_pairs'] for g in matches),
        changed_drags=sum(g.get('state_rank',{}).get('greedy',{}).get('drags',0) for g in matches))
    metrics['risk_interventions']=risk_summary(checks+[r for r in s['history'] if r['event']=='verify'])
    metrics['main_runs']=main_runs(played)
    metrics['retention']=retention(live)
    if (OUT/'paired-drags').exists():
        from sts2_paired_rank import audit
        paired=audit(live)
        metrics['preference_audit']={k:paired[k] for k in ('groups','seeds')}
        for method in ('context','local'):
            if method in paired:
                stats=paired[method]['past_only']
                metrics['preference_audit'][method]=dict(n=stats['n'],correct=stats['correct'])
    metrics['saved_branches']=len((s.get('pending') or {}).get('branches',[]))
    pending=(s.get('pending') or {}).get('trials',[])
    metrics['exploration_act1_completions']=sum(g.get('outcomes',[]).count('act1_complete') for g in groups)
    metrics['pending_act1_completions']=sum(t['reason']=='act1_complete' for t in pending)
    for filename in ('boss-retest.json','boss-retest-done.json'):
        path=OUT/filename
        if path.exists():
            probe=json.loads(path.read_bytes())
            metrics['boss_retests']=[dict(seed=r['seed'],session=r['session'],outcome=r['result']['reason'],
                hp=r['terminal']['hp'],act_index=r['terminal']['actIndex']) for r in probe.get('trials',[])]
            break
    write(OUT/'learning-report.json',metrics)
    print({k:v for k,v in metrics.items() if k not in ('time','last_verified','camps','main_runs')})
    print('Latest camps',metrics['camps'][-3:])

if __name__=='__main__':
    torch.set_num_threads(2)
    summarize()
