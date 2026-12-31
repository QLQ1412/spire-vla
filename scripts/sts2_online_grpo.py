"""Online map-to-map GRPO. The game and actor stay resident between updates."""
import time,json,math,copy,os,hashlib,traceback
from pathlib import Path
import torch
from sts2_online_env import OUT,read,write,exclusive,check,mapkey
from sts2_online_policy import Actor,update,remember,LAB,sha
from sts2_online_rank import pack,unpack,comparison,fork_data,verify_needed,verdict
from sts2_visual_margin import MemoryRank,propose_local

JOURNAL=OUT/'live.json'
SAVE=OUT/'state.pt'
GROUP=4
MAX_ACTIONS=140
LOSS_FRACTION=.20
INITIAL=('7Q4C8TA26XZ','D13B67C1AF1','AAEE3592132')
def seed_for(n):
    if n<len(INITIAL):return INITIAL[n]
    return hashlib.sha256(('live-grpo-%d'%n).encode()).hexdigest()[:11].upper()

def reason(start,e,steps,repeats):
    if e['dead'] or e['hp']<=0:return 'death'
    if e['complete'] and (e['actIndex']==1 if 'actIndex' in e else e['floor']>=18):
        return 'act1_complete'
    if e['map'] and e['floor']==start+1:return 'map_return'
    if e['floor']<start or e['floor']>start+1:raise ValueError('Discontinuous node')
    if repeats>=6:return 'stuck'
    if steps>=MAX_ACTIONS:return 'limit'

def outcome(first,last,why,steps,idle,entry,min_hp=None):
    loss=max(0,first['hp']-last['hp'])
    threshold=math.ceil(first['maxhp']*LOSS_FRACTION)
    ok=why in ('map_return','act1_complete')
    reward=(100 if ok else -100)-loss-.5*min(idle,8)
    # A fight can heal on victory. Retain a small, capped signal for recovered damage.
    dip=max(0,first['hp']-min_hp) if min_hp is not None else loss
    if ok and entry and entry['room']=='CombatRoom':
        reward-=.25*min(12,max(0,dip-loss))
    if why in ('invalid','limit','stuck'):reward-=15
    if why=='act1_complete':reward+=30
    trigger=None
    if not ok:trigger=why
    elif loss>=threshold:trigger='hp_drop'
    return dict(reason=why,reward=reward,hp_in=first['hp'],hp_out=last['hp'],loss=loss,threshold=threshold,
        trigger=trigger,steps=steps,idle=idle,floor=last['floor'],entry=entry,returned=ok,dip=dip)

def single_enemy_progress(seq):
    """Use only observed, comparable HP values. A blank death frame is not a kill."""
    first=last=None
    for sig in seq:
        enemies=[x.split(':') for x in sig.split('|') if x.startswith('enemy:')]
        if not enemies:continue
        if len(enemies)!=1 or len(enemies[0])!=4:return None
        _,slot,name,hp=enemies[0]
        if not hp.isdigit() or not 0<int(hp)<100000:return None
        if last is not None and int(hp)>last[2]:return None
        last=(slot,name,int(hp))
        if first is None:first=last
        if last[:2]!=first[:2] or last[2]>first[2]:return None
    if not first:return None
    return dict(enemy=list(first),fraction=1-last[2]/first[2])

def combat_progress(seq):
    """Conservative damage estimate. Never assume that an absent target died."""
    single=single_enemy_progress(seq)
    if single:return single
    initial={}
    latest={}
    for sig in seq:
        seen={}
        for token in sig.split('|'):
            if not token.startswith('enemy:'):continue
            parts=token.split(':')
            if len(parts)!=4:return None
            _,slot,name,hp=parts
            key=(slot,name)
            if not hp.isdigit() or not 0<int(hp)<100000 or key in seen:return None
            seen[key]=int(hp)
        if not seen:continue
        if not initial:
            if len(seen)<2:return None
            initial=seen.copy()
            latest=seen.copy()
        if any(key not in latest or hp>latest[key] for key,hp in seen.items()):return None
        latest.update(seen)
    if not initial:return None
    return dict(enemy=[[k[0],k[1],v] for k,v in sorted(initial.items())],
                fraction=1-sum(latest.values())/sum(initial.values()))

def group_scores(trials):
    base=[r['reward'] for r in trials]
    if not trials or not all(r['reason']=='death' for r in trials):return base
    # Normalizing a tiny difference in idle count would otherwise produce a full
    # advantage even when all four rollouts die with the same health loss.
    if all('idle' in r for r in trials):
        neutral=[r['reward']+.5*min(r['idle'],8) for r in trials]
        if len(set(neutral))==1:base=neutral
    if len(set(base))!=1 or not all(r.get('progress') for r in trials):return base
    if any(r['progress']['enemy']!=trials[0]['progress']['enemy'] for r in trials):return base
    fractions=[r['progress']['fraction'] for r in trials]
    if max(fractions)-min(fractions)<.05:return base
    return [a+10*b for a,b in zip(base,fractions)]

def episode(game,model,obs,show,*,explore=False,fixed=None,expected=None,trace=None):
    model.reset()
    first=obs['env']
    if not first['map'] or obs['snap'] is None:raise ValueError('Map required')
    first_seed=obs['snap'].get('rng',{}).get('seed','')
    start=first['floor']
    min_hp=first['hp']
    rows=[]
    entry=None
    seq=[]
    prefix=[]
    idle=stale=steps=refreshes=0
    while True:
        e=obs['env']
        min_hp=min(min_hp,e['hp'])
        if e['floor']==start+1 and entry is None:
            entry=dict(coord=e['coord'],room=e['room'])
            if expected and entry!=expected:raise ValueError('Different target node')
            if entry['room']=='RestSiteRoom' and getattr(model,'recovery',None) is not None:
                from sts2_online_probe import keep_frame
                seed=first_seed
                slot=hashlib.sha256((seed+str(start)).encode()).digest()[0]%12
                report=keep_frame(obs['png'],f'live-{slot}',model.recovery,dict(seed=seed,hp=e['hp'],floor=e['floor']))
                print('camp frame',report,flush=True)
        why=reason(start,e,steps,stale)
        if why:break
        if fixed is not None and steps<len(fixed):
            action=fixed[steps]
            sample=None
        else:
            if fixed is not None and entry is None:raise ValueError('Map action did not enter the original node')
            # The actor never sees the keys, HP, floor, action list or reward.
            if trace is not None:trace.prepare(model)
            inference_start=time.perf_counter()
            fast_before=getattr(model,'fast',0)
            action,sample=model.act(obs['png'],explore)
            if hasattr(model,'latencies'):
                model.latencies.append((model.fast!=fast_before,1000*(time.perf_counter()-inference_start)))
        if action is None:
            why='invalid'
            break
        before=obs
        obs=game.command('act',action=action)
        if obs['env'].get('stale'):
            refreshes+=1
            if refreshes>4:raise RuntimeError('No stable online frame after state changes')
            # The plugin rejected this inference before any mouse input.
            # Preserve already executed switches and their indices.
            memory=getattr(model,'rank_memory',None)
            if sample is not None and memory is not None and memory.store:
                memory.reject_frame()
                model.rank_memory=None
                try:model.reset()
                finally:model.rank_memory=memory
            else:model.reset()
            continue
        if sample is not None:
            rows.append(sample)
            if trace is not None:
                trace.append(sample,before,obs)
                trace.executed(action)
        if entry is None:prefix.append(action)
        seq.append(e['signature'])
        steps+=1
        sig=obs['env']['signature']
        if sig in seq[-2:]:
            stale+=1
            idle+=1
            if stale>=2 and hasattr(game,'rate'):game.rate=1.
        else:stale=0
        if steps%4==0 or steps==1:show(obs['env'],steps)
    result=outcome(first,obs['env'],why,steps,idle,entry,min_hp)
    if refreshes:result['refreshes']=refreshes
    if why=='death' and entry and entry['room']=='CombatRoom' and start<=16:
        result['progress']=combat_progress(seq)
    return obs,result,rows,prefix

def save(state,head):
    # One atomic checkpoint includes the new head and the map to continue from.
    tmp=SAVE.with_suffix('.tmp')
    torch.save(dict(state=state,head=head.state_dict(),config=sha(LAB/'switch.policy.json')),tmp)
    os.replace(tmp,SAVE)

def cache_group(combat):
    # Bounded offline comparison set. Exclude save games, images and runtime state.
    folder=OUT/'group-cache'
    folder.mkdir(exist_ok=True)
    row={k:combat[k] for k in ('group','scores','head','branches','bank','greedy','trials','result',
                              'seed','labels','matched') if k in combat}
    target=folder/f"{combat['group']%24:02}.pt"
    tmp=target.with_suffix('.tmp')
    torch.save(dict(state=dict(last_combat=row)),tmp)
    os.replace(tmp,target)

def load(model):
    if not SAVE.exists():
        return dict(run=0,nodes=0,updates=0,groups=0,completed=0,deaths=0,failures=0,
                    before=None,pending=None,history=[],warmup=False)
    obj=torch.load(SAVE,map_location='cpu',weights_only=True)
    if obj['config']!=sha(LAB/'switch.policy.json'):raise ValueError('Actor version changed')
    model.head.load_state_dict(obj['head'])
    return obj['state']

def retry_tied_group(state,path):
    """At the next run boundary, retry an uninformative group under the revised reward."""
    if state['pending'] or not state['history']:return False
    if state['before'] and state['before'].get('visited_map_coords'):return False
    last=state['history'][-1]
    if (last.get('event')!='group' or last.get('skipped')!='identical rewards'
        or last.get('outcomes')!=['death']*GROUP or 'raw_rewards' in last):return False
    prev=torch.load(path,map_location='cpu',weights_only=True)
    old=prev['state']
    if (prev['config']!=sha(LAB/'switch.policy.json') or not old['pending']
        or old['groups']+1!=state['groups'] or old['updates']!=state['updates']
        or old['nodes']!=state['nodes'] or old['run']+1!=state['run']
        or old['pending']['after'] or old['pending']['result']['floor']!=last['floor']
        or old['before']['rng']['seed']!=last['seed']):return False
    state.update(run=old['run'],before=old['before'],pending=old['pending'])
    return True

def queue_previous(s,path):
    """One post-update greedy check of a saved pre-group map. Never replace the main run."""
    if not path.is_file() or s.get('verify') or s.get('pending'):return False
    source=torch.load(path,map_location='cpu',weights_only=True)
    old=source['state']
    pending=old.get('pending')
    if not pending or source['config']!=sha(LAB/'switch.policy.json'):return False
    seed=old['before']['rng']['seed']
    r=pending['result']
    group=next((g for g in reversed(s['history']) if g['event']=='group'),None)
    if (not group or old['groups']+1!=s['groups'] or old['updates']+1!=s['updates']
            or (s.get('last_verify') or {}).get('group')==s['groups']
            or group['seed']!=seed or group['floor']!=r['floor']
            or not pending['prefix'] or not r['entry'] or r['entry']['room']!='CombatRoom'):return False
    s['verify']=dict(before=old['before'],result=r,prefix=pending['prefix'],seed=seed,variant='grpo',
                     reference=source['head'])
    return True

def queue_local(model,s,path):
    if s.get('pending') or s.get('verify') or not path.is_file():return False
    obj=torch.load(path,map_location='cpu',weights_only=True)
    old=obj['state']
    c=s.get('last_combat')
    if (obj['config']!=sha(LAB/'switch.policy.json') or not old.get('pending') or not c
            or old['groups']+1!=s['groups'] or c['group']!=s['groups']
            or (s.get('last_verify') or {}).get('group')==s['groups']):return False
    p=old['pending']
    r=p['result']
    group=next((g for g in reversed(s['history']) if g['event']=='group'),None)
    if not group or group['seed']!=old['before']['rng']['seed'] or group['floor']!=r['floor']:return False
    if not all(torch.equal(x,y) for x,y in zip(c['greedy'][0],p['greedy'][0],strict=True)):return False
    pair=propose_local(model.head,unpack(c['greedy'])[0],r,unpack(c['branches']),c['trials'])
    if not pair:return False
    s['verify']=dict(before=old['before'],result=r,prefix=p['prefix'],seed=group['seed'],
          variant='risk_control',local=pair)
    return True

def queue_near_miss(s):
    """Restore a close defeat once, without replacing the committed main map."""
    from sts2_risk_probe import near_miss
    c=s.get('last_combat')
    if (s.get('verify') or not c or c.get('group')!=s['groups'] or
        s.get('near_miss_group')==s['groups'] or not c.get('before') or not c.get('prefix')
        or not c.get('head') or not near_miss(c.get('result',{}),c.get('trials',[]))):return False
    seed=c['before']['rng']['seed']
    s['verify']=dict(before=c['before'],result=c['result'],prefix=c['prefix'],seed=seed,
                     variant='risk_control',near_miss=True)
    s['near_miss_group']=s['groups']
    return True

def train(game,model,s):
    advisor=getattr(model,'advisor',None)
    def status(phase,**data):
        info={k:s[k] for k in ('run','nodes','updates','groups','completed','deaths','failures')}
        info.update(phase=phase,seed=data.pop('seed',seed_for(s['run'])),session=game.token,pid=game.pid,
                    fast=model.fast,history=s['history'][-12:],time=time.time(),**data)
        if advisor is not None:
            info['visual_memory']=dict(shadow=advisor.shadow,pairs=len(advisor.memory),**advisor.counts)
        info['last_verify']=s.get('last_verify')
        if hasattr(model,'recovery_stats'):info['recovery']=dict(model.recovery_stats)
        info['verified_pairs']=len(s['accepted_visual'][0]) if s.get('accepted_visual') else 0
        info['deployment']=s.get('deployment')
        info['main_effects']=s.get('main_effects')
        info['battle_policy']=bool(s.get('battle_policy'))
        info['last_battle_test']=s.get('last_battle_test')
        info['static_inference']=getattr(model,'static',False)
        if hasattr(game,'frames'):info['frame_channel']=vars(game.frames).copy()
        if getattr(model,'latencies',None):
            from sts2_online_env import latency_summary
            info['inference_ms']={name:latency_summary([t for quick,t in model.latencies if quick==flag])
                                  for name,flag in [('student',True),('qwen',False)]}
        write(JOURNAL,info)
        if hasattr(game,'start_audit'):game.start_audit()
    def commit():
        s['history']=s['history'][-48:]
        save(s,model.head)
    def log(event):
        s['history'].append(event)
        print(json.dumps(event),flush=True)
    obs=None
    while True:
        check()
        seed=seed_for(s['run'])
        if s.get('verify'):
            task=s['verify']
            if task['variant']=='battle_rank':
                from sts2_winner_policy import verify
                result=verify(game,model,s,episode,status)
                if result:
                    s['last_battle_test']=result
                    log(result)
                    s['verify']=None
                obs=None
                commit()
                continue
            original=task['result']
            if hasattr(game,'rate'):
                game.rate=original.get('pace',1.)
                game.fast_drag=task.get('fast_drag',False)
            def checking(e,n):
                status('verify',seed=task['seed'],floor=e['floor'],hp=e['hp'],actions=n,variant=task['variant'],
                       source=task.get('proposal',{}).get('source'),near_miss=task.get('near_miss',False),
                       repetition=2 if task.get('first_pair') else 1)
            status('verify_restore',seed=task['seed'],floor=original['floor'],variant=task['variant'])
            start=game.restore(task['before'])
            reference=copy.deepcopy(model.head)
            if task.get('reference'):reference.load_state_dict(task['reference'])
            base=copy.deepcopy(model.head.state_dict())
            if task.get('candidate'):model.head.load_state_dict(task['candidate'])
            if task['variant']=='local_rank':
                model.rank_memory=MemoryRank(s.get('accepted_visual')).merged(task['patch'],probe=True)
            from sts2_risk_probe import Trace,attack_choice
            control_phase=task['variant'] in ('local_control','risk_control')
            risk=task.get('proposal',{}).get('source')=='risk_probe'
            replay=task.get('paired_prefix') if risk else None
            trace=Trace(collect=control_phase and not risk,replay=replay)
            fixed=task['prefix']+(replay['actions'] if replay else [])
            _,after,rows,_=episode(game,model,start,checking,fixed=fixed,expected=original['entry'],trace=trace)
            if control_phase:
                combat=s.get('last_combat') or {}
                pair=None
                if (not risk and combat.get('group')==s['groups']
                        and after['reason'] in ('death','map_return','act1_complete')):
                    retry=task.pop('untested',None)
                    if retry:pair=trace.relocate(*retry,model.head)
                    if not pair and not task.get('near_miss') and combat.get('matched'):
                        from sts2_state_credit import propose as state_proposal
                        pair=state_proposal(trace,combat,model.head)
                    if not pair and task.get('local'):
                        pair=trace.anchor(*task['local'],model.head)
                    if not pair and (not task.get('near_miss') or after['reason']=='death'):
                        from sts2_visual_effects import propose as effect_proposal
                        pair=effect_proposal(trace,model.head,task['seed'],s['groups'])
                    if not pair and task.get('near_miss') and after['reason']=='death':
                        pair=attack_choice(trace,combat['head'],model.head)
                    if not pair and (not task.get('near_miss') or after['reason']=='death'):
                        pair=trace.propose(combat.get('head'),model.head)
                    if not pair and not task.get('near_miss') and combat.get('branches'):
                        from sts2_grpo_consensus import propose
                        pair=propose(trace,combat,model.head)
                    if pair:
                        task['paired_prefix']=trace.fork(pair[1])
                        task['next_turn']=trace.next_turn_key(pair[1]['frame'])
                        try:
                            from sts2_horizon import shadow
                            pair[1]['shadow']=shadow(trace,*pair)
                        except (OSError,ValueError,RuntimeError) as exc:
                            print('optional horizon check skipped',exc,flush=True)
                    print('risk alternatives',len(trace.evidence),pair[1] if pair else 'none',flush=True)
                    write(OUT/f"risk-probe-{s['groups']%24:02}.json",dict(group=s['groups'],seed=task['seed'],
                          result=after,proposed=pair[1] if pair else None,alternatives=trace.evidence))
                if task['variant']=='risk_control':
                    if not pair:
                        log(dict(event='risk_skip',seed=task['seed'],floor=original['floor'],
                                 group=s['groups'],near_miss=task.get('near_miss',False),control=after,
                                 reason='control survived' if after['returned'] and task.get('near_miss') else 'no supported alternative'))
                        s['verify']=None
                        obs=None
                        commit()
                        continue
                    task.update(patch=pair[0],proposal=pair[1])
                elif pair and not task.get('first_pair'):
                    task['risk_fallback']=pair
                if risk:
                    task['repeat_matched']=trace.matched_control(
                        task['proposal']['state'],task['patch'][1][0])
                    task['next_turn']=trace.next_turn_key(1)
                task.update(variant='local_rank',baseline=after)
                print('matched control',after,flush=True)
                commit()
                continue
            decision=verdict(original,after)
            control=comparison(reference,rows)
            adopted=bool(task.get('candidate') and decision=='better' and control['drags']>0)
            if not adopted:model.head.load_state_dict(base)
            record=dict(event='verify',seed=task['seed'],floor=original['floor'],variant=task['variant'],
                        before=original,after=after,verdict=decision,adopted=adopted,group=s['groups'],
                        control=control,reference='grpo' if task.get('candidate') else 'pre_update')
            if task['variant']=='local_rank':
                mem=model.rank_memory
                changes=[x for x in mem.switches if x['key']==len(mem.store[0])-1]
                paired=verdict(task['baseline'],after)
                keep=bool(risk and changes and paired=='better' and decision=='better')
                if risk:
                    record['near_miss']=task.get('near_miss',False)
                    matched=bool(task.get('repeat_matched',True)
                                 and trace.matches(changes,task['proposal']['state'])
                                 and (not replay or changes[0]['step']==1))
                    record['replayed']=len(replay['actions']) if replay else None
                    record['matched_state']=matched
                    record['diagnostic']=trace.diagnose(task['patch'],task['proposal']['state'],model.head,changes)
                    record['turn_loss']=trace.turn_loss(changes) if matched else None
                    end=trace.next_turn_key(changes[0]['step']) if matched else None
                    record['same_next_turn']=bool(end and end==task.get('next_turn'))
                    keep=keep and matched and replay is not None and task['baseline']['reason'] in (
                        'death','map_return','act1_complete') and (not task['baseline']['returned']
                                              or task['baseline']['loss']-after['loss']>=3)
                    if record['same_next_turn']:keep=False
                    if task.get('near_miss'):
                        keep=keep and task['baseline']['reason']=='death' and after['returned']
                # Every candidate needs two separate matched wins, including local returns.
                if keep and not task.get('first_pair'):
                    task.update(variant='local_control',first_pair=dict(control=task['baseline'],
                                candidate=after,switches=changes,turn_loss=record.get('turn_loss'),
                                diagnostic=record.get('diagnostic')))
                    model.rank_memory=MemoryRank(s.get('accepted_visual'))
                    print('replicate candidate',task['first_pair'],flush=True)
                    commit()
                    continue
                if keep:
                    if risk:
                        mem.store[3][-1]=max(changes[0]['boost'],task['first_pair']['switches'][0]['boost'])
                    if risk and (s.get('pending') or {}).get('branches'):
                        # Do not alter the sampling policy mid-group.
                        s['next_visual']=mem.store
                        record['activate_after_group']=s['groups']+1
                    else:s['accepted_visual']=mem.store
                model.rank_memory=MemoryRank(s.get('accepted_visual'))
                record.update(baseline=task['baseline'],adopted=keep,paired=paired,
                    reference='grpo_control',control=dict(frames=len(rows),changes=len(changes),drags=len(changes)),
                    switches=changes,proposal=task['proposal'],first_pair=task.get('first_pair'))
            s['last_verify']=record
            s['last_verify_rows']=pack([rows])
            log(record)
            s['verify']=None
            fallback=task.get('risk_fallback')
            if fallback and not record['adopted'] and not task.get('first_pair'):
                from sts2_visual_margin import distance
                if (distance(task['patch'][2][0],fallback[0][2][0])>55 or
                        abs(task['proposal']['frame']-fallback[1]['frame'])>=2):
                    task.pop('risk_fallback')
                    task.update(patch=fallback[0],proposal=fallback[1])
                    s['verify']=task
            obs=None
            commit()
            continue
        if s['pending'] is None:
            if obs is None:
                status('resume' if s['before'] else 'new')
                obs=game.restore(s['before']) if s['before'] else game.command('new',seed=seed)
                if not obs['snap'] or obs['snap']['rng']['seed']!=seed:raise RuntimeError('Initial map missing')
                s['before']=obs['snap']
                commit()
            if hasattr(game,'rate'):
                cfg=OUT/'pace.json'
                options=read(cfg) if cfg.exists() else {}
                game.rate=float(options.get('factor',1.))
                game.fast_drag=bool(options.get('fast_drag',False))
            status('play',floor=obs['env']['floor'],hp=obs['env']['hp'])
            def live(e,n):status('play',floor=e['floor'],hp=e['hp'],actions=n)
            if hasattr(game,'d') and obs['env']['floor']==16 and (OUT/'film-once').is_file() and not (game.d/'film-result.json').exists():
                (OUT/'film-once').rename(game.d/'film.request')
                game.boss_film=True
            from sts2_risk_probe import Trace
            main_trace=Trace(collect=True,images=False) if advisor is not None else None
            obs,r,greedy,prefix=episode(game,model,obs,live,trace=main_trace)
            memory=getattr(model,'rank_memory',None)
            if memory is not None:
                stats=s.setdefault('deployment',dict(nodes=0,frames=0,changed_nodes=0,switches=0))
                stats['nodes']+=1
                stats['frames']+=memory.calls
                stats['changed_nodes']+=int(bool(memory.switches))
                stats['switches']+=len(memory.switches)
                r['visual_switches']=list(memory.switches)
            if getattr(game,'boss_film',False):
                game.boss_film=False
                write(game.d/'film-result.json',dict(seed=seed,result=r,terminal=obs['env']))
            if hasattr(game,'rate'):r['pace']=game.rate
            r['fast_drag']=getattr(game,'fast_drag',False)
            s['nodes']+=1
            if r['reason']=='death':s['deaths']+=1
            if not r['returned']:s['failures']+=1
            if r['reason']=='act1_complete':s['completed']+=1
            # One real combat for end-to-end verification. After that, event-driven only.
            if not s['warmup'] and r['entry'] and r['entry']['room']=='CombatRoom':
                s['warmup']=True
                if not r['trigger']:r['trigger']='first_combat_check'
            if main_trace is not None:
                from sts2_main_effects import review
                try:review(s,main_trace,model.head,seed,prefix,r,getattr(game,'fast_drag',False))
                except (OSError,RuntimeError,ValueError) as exc:
                    print('main effect review skipped',exc,flush=True)
                del main_trace
            log(dict(event='play',seed=seed,**r))
            after=obs['snap'] if r['reason']=='map_return' else None
            if r['trigger'] and r['reason']!='act1_complete':
                s['pending']=dict(result=r,prefix=prefix if r['entry'] else None,after=after)
                if advisor is not None:s['pending']['greedy']=pack([greedy[len(prefix):]])
            else:
                s['before']=after
                if after is None:
                    s['run']+=1
                    obs=None
            commit()
            if not s['pending']:continue
        pending=s['pending']
        failure=pending['result']
        trials=list(pending.get('trials',[]))
        samples=unpack(pending.get('branches',[]))
        if len(samples)!=len(trials) or len(trials)>GROUP:raise ValueError('Bad branch checkpoint')
        if samples:
            torch.set_rng_state(pending['rng'])
            if 'cuda_rng' in pending:torch.cuda.set_rng_state(pending['cuda_rng'])
        for i in range(len(trials),GROUP):
            check()
            def branch(e,n):
                status('grpo',trigger=failure['trigger'],floor=e['floor'],hp=e['hp'],actions=n,
                       branch=i+1,group=GROUP,trials=trials)
            status('restore',trigger=failure['trigger'],branch=i+1,group=GROUP,trials=trials)
            if hasattr(game,'turn_trial'):
                # Ensure the same mouse pacing even when restarting mid-group.
                game.rate=failure.get('pace',1.)
                game.fast_drag=bool(read(OUT/'pace.json').get('fast_drag',False)) if (OUT/'pace.json').exists() else False
                game.turn_trial=bool((OUT/'turn-trial.json').exists() and
                    read(OUT/'turn-trial.json').get('group')==s['groups']+1 and i>=2)
            start=game.restore(s['before'])
            from sts2_risk_probe import Trace
            from sts2_state_credit import labels
            trace=Trace()
            _,result,rows,_=episode(game,model,start,branch,explore=True,fixed=pending['prefix'],
                                    expected=failure['entry'],trace=trace)
            if hasattr(game,'turn_trial'):game.turn_trial=False
            trials.append(result)
            samples.append(rows)
            print('branch',i+1,result,flush=True)
            if advisor is not None:
                pending.setdefault('labels',[None]*i).append(labels(trace))
                pending.update(trials=trials,branches=pack(samples),rng=torch.get_rng_state())
                if model.head.out.weight.is_cuda:pending['cuda_rng']=torch.cuda.get_rng_state()
                commit()
        status('update',trials=trials)
        scores=group_scores(trials)
        original_head=copy.deepcopy(model.head) if advisor is not None else None
        info=update(model.head,samples,scores,s.get('bank'))
        # The first different drag under a common prefix is only weak evidence.
        # Finish all rollouts and replay checks before admitting anything.
        if (advisor is not None and failure['entry'] and failure['entry']['room']=='CombatRoom'
                and all(t['entry']==failure['entry'] and t['reason'] in ('death','map_return','act1_complete') for t in trials)):
            info['new_pairs']=advisor.memory.learn(samples,scores)
            s['visual_pairs_v1']=advisor.memory.store
            from sts2_risk_probe import near_miss
            close=near_miss(failure,trials)
            from sts2_state_credit import comparisons,preferences
            matched=comparisons(samples,pending.get('labels'),trials)
            info['matched_states']=len({m['key'] for m in matched})
            info['matched_pairs']=len(matched)
            if pending.get('greedy'):
                trace=unpack(pending['greedy'])[0]
                info['greedy']=comparison(model.head,trace)
                pairs=fork_data(samples,scores)
                info['forks']=len(pairs)
                if matched:pairs=preferences(matched)
                s['last_combat']=dict(greedy=pending['greedy'],branches=pending['branches'],scores=scores,
                    seed=seed,labels=pending.get('labels'),matched=matched,
                    group=s['groups']+1,head={k:v.cpu().clone() for k,v in original_head.state_dict().items()},
                    bank=s.get('bank'),trials=trials,before=s['before'],prefix=pending['prefix'],result=failure)
                try:cache_group(s['last_combat'])
                except (RuntimeError,OSError) as exc:print('offline cache skipped',exc,flush=True)
                task=dict(before=s['before'],result=failure,prefix=pending['prefix'],seed=seed)
                from sts2_winner_policy import schedule
                multi=schedule(s['last_combat'],model.head)
                if multi:
                    s['verify']=multi
                    info['battle_changes']=multi['changes']
                elif close:
                    info['near_miss']=True
                elif matched:
                    # Assess the matched preference update on frozen frames. Only an
                    # isolated counterfactual is allowed into the live visual memory.
                    challenger=update(original_head,samples,scores,s.get('bank'),pairs=pairs)
                    challenger['greedy']=comparison(original_head,trace)
                    info['state_rank']=challenger
                    s['verify']=dict(task,variant='risk_control')
                elif 'skipped' not in info and verify_needed(failure,info['greedy']):
                    s['verify']=dict(task,variant='grpo',reference=original_head.state_dict())
                elif 'skipped' not in info and pairs and any(t['returned'] for t in trials):
                    challenger=update(original_head,samples,scores,s.get('bank'),pairs=pairs)
                    challenger['greedy']=comparison(original_head,trace)
                    info['rank']=challenger
                    if 'skipped' not in challenger and verify_needed(failure,challenger['greedy']):
                        s['verify']=dict(task,variant='grpo_rank',candidate=original_head.state_dict())
                if not s.get('verify') and any(t['returned'] for t in trials):
                    local=propose_local(model.head,trace,failure,samples,trials)
                    if local:
                        info['local_proposal']=local[1]
                        s['verify']=dict(task,variant='risk_control',local=local)
                if (not s.get('verify') and failure['trigger'] in ('death','hp_drop') and
                        any(t['returned'] for t in trials) and failure['floor']<=17
                        and (OUT.parent.parent/'sts2-unified/small-lab/turns/trials/selection.json').is_file()):
                    s['verify']=dict(task,variant='risk_control')
        if 'skipped' not in info:
            best=max(range(len(trials)),key=scores.__getitem__)
            if trials[best]['returned']:
                s['bank']=remember(model.head,s.get('bank'),samples[best])
        info['stored']=len(s['bank'][0]) if s.get('bank') else 0
        s['groups']+=1
        if info.get('near_miss'):queue_near_miss(s)
        if 'skipped' not in info:s['updates']+=1
        log(dict(event='group',seed=seed,trigger=failure['trigger'],floor=failure['floor'],
                 rewards=scores,raw_rewards=[r['reward'] for r in trials],outcomes=[r['reason'] for r in trials],**info))
        # A successful training branch never replaces the original trajectory.
        s['before']=pending['after']
        s['pending']=None
        if s.get('next_visual'):
            s['accepted_visual']=s.pop('next_visual')
            model.rank_memory=MemoryRank(s['accepted_visual'])
        if s['before'] is None:s['run']+=1
        obs=None
        commit()
        status('committed',last_update=info)

def boss_retest(game,actor,state):
    """Optional bounded, greedy evaluation. Keep training trajectory and RNG separate."""
    request=OUT/'boss-retest.json'
    if not request.exists():return
    config=read(request)
    seed=config['seed']
    if not seed.isalnum() or len(seed)>20:raise ValueError('Invalid evaluation seed')
    saved=torch.load(OUT/f'boss-{seed}.pt',map_location='cpu',weights_only=True)
    snap=saved['state']['before']
    if saved['config']!=sha(LAB/'switch.policy.json') or snap['rng']['seed']!=seed or len(snap['visited_map_coords'])!=16:
        raise ValueError('Unexpected boss start')
    trials=config.setdefault('trials',[])
    game.rate=.66
    with torch.random.fork_rng(devices=[0]):
        while len(trials)<min(3,config['attempts']) and not any(t['result']['reason']=='act1_complete' for t in trials):
            check()
            def live(e,n):
                status={k:state[k] for k in ('run','nodes','updates','groups','completed','deaths','failures')}
                write(JOURNAL,dict(status,phase='boss_retest',time=time.time(),session=game.token,pid=game.pid,
                    seed=seed,floor=e['floor'],hp=e['hp'],actions=n,attempt=len(trials)+1))
                game.start_audit()
            live(dict(floor=16,hp=snap['players'][0]['current_hp']),0)
            obs=game.restore(snap)
            game.boss_film=True
            game.receipts=f'receipts-{len(trials)+1}'
            end,r,_,_=episode(game,actor,obs,live)
            game.boss_film=False
            record=dict(session=game.token,receipts=game.receipts,seed=seed,result=r,terminal=end['env'])
            trials.append(record)
            write(game.d/'film-result.json',record)
            write(request,config)
            print('boss evaluation',record,flush=True)
    request.replace(OUT/'boss-retest-done.json')
    game.rate=1.
    actor.reset()

def run_session(actor,state):
    from sts2_online_probe import run_cases
    from sts2_bbm import Episodes,Advisor
    from sts2_online_env import RUN,ReceiptTimeout,game_exited
    for attempt in range(3):
        try:
            with exclusive() as game:
                run_cases(game,actor)
                boss_retest(game,actor,state)
                from sts2_winner_policy import trial
                trial(game,actor,state,episode)
                train(game,actor,state)
                return
        except (RuntimeError,ReceiptTimeout) as error:
            if attempt==2 or (not isinstance(error,ReceiptTimeout) and 'No stable online frame' not in str(error)):raise
            # The failed command is never replayed. Wait for the instrumented game
            # to finish its own shutdown before restoring the last clean checkpoint.
            print('retry observation',attempt+1,game.token,flush=True)
            for i in range(40):
                check()
                if (RUN/game.token/'done').exists():break
                if i%10==0 and game_exited(game.pid):break
                time.sleep(.5)
            else:raise
            time.sleep(6)
            check()
            state=load(actor)
            actor.advisor=Advisor(Episodes(state.get('visual_pairs_v1')),shadow=True)
            actor.rank_memory=MemoryRank(state.get('accepted_visual'))
            from sts2_winner_policy import Winner
            actor.battle=Winner.restore(state.get('battle_policy'))
            actor.reset()

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    try:
        check()
        # Load the coupled review modules together at session start. A late
        # import during a live source edit can mix incompatible versions.
        import sts2_state_credit,sts2_visual_effects,sts2_main_effects,sts2_winner_policy
        torch.set_num_threads(2)
        torch.manual_seed(591)
        from collections import deque
        actor=Actor(static=os.environ.get('STS2_EAGER')!='1')
        actor.latencies=deque(maxlen=512)
        state=load(actor)
        from sts2_bbm import Episodes,Advisor
        actor.advisor=Advisor(Episodes(state.get('visual_pairs_v1')),shadow=True)
        actor.rank_memory=MemoryRank(state.get('accepted_visual'))
        from sts2_winner_policy import Winner
        actor.battle=Winner.restore(state.get('battle_policy'))
        if (OUT/'recovery.pt').is_file():
            from sts2_recovery_net import load as load_recovery
            actor.recovery=load_recovery(OUT/'recovery.pt')
            print('recovery policy',sha(OUT/'recovery.pt'),flush=True)
        if queue_previous(state,OUT/'verify-once.pt'):save(state,actor.head)
        if queue_local(actor,state,OUT/'local-once.pt'):save(state,actor.head)
        if queue_near_miss(state):save(state,actor.head)
        if os.environ.get('STS2_RETRY_TIED')=='1':
            print('retry tied group',retry_tied_group(state,OUT/'floor13-pending.pt'),flush=True)
        torch.manual_seed(591+state['nodes']*31+state['groups'])
        run_session(actor,state)
    except Exception as exc:
        old=read(JOURNAL) if JOURNAL.exists() else {}
        old.update(phase='paused' if isinstance(exc,InterruptedError) else 'error',error=str(exc),time=time.time())
        write(JOURNAL,old)
        if not isinstance(exc,InterruptedError):raise

if __name__=='__main__':main()
