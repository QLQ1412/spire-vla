"""Grouped combat rollouts with an optional single-turn diagnostic. State is for evaluation."""
import argparse,hashlib,json,math,os,subprocess,time
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from PIL import Image
from sts2_unified import selected,geometry,denorm,small,atomic,ROOT as UNIFIED
from sts2_mouse_infer import steady_click,decode
from sts2_nodes import ROOT
from sts2_spatial_cache import encoder,read_rgb
from sts2_fusion_cache import projection,project

OUT=UNIFIED.parent/'sts2-combat-grpo'
OUT.mkdir(exist_ok=True)
BASE=UNIFIED/'supervised'
TEMP=1.05
DEMO=ROOT/'run-639333697536001370/original/nodes/0-1-3-0.save'


def read_state(file):
    lines=file.read_text().splitlines()
    _,floor,room,hp,gold,turn,energy,block,*rest=lines[0].split()
    mobs=[s.split()[0].split(':') for s in lines if s.startswith('enemy:')]
    return dict(floor=int(floor),room=room,hp=int(hp),turn=int(turn),energy=int(energy),
                mobs={k[1]:int(k[3]) for k in mobs},keys=sorted(s.split()[0] for s in lines if s.startswith(('hand:','enemy:'))),
                block=int(block),reward=any(s.startswith('reward:') for s in lines),
                selection=sorted(s.split()[0] for s in lines if s.startswith(('NPeekButton:','NConfirmButton:'))))


def finish(states,full=False,cap=8):
    a,b=states[0],states[-1]
    if not a['mobs'] or a['room']!='CombatRoom' or a['turn']<=0:raise ValueError('Not a combat decision')
    if a['floor']!=b['floor']:raise ValueError('Unexpected floor change')
    if b['hp']<=0:return 'death'
    if not b['mobs']:return 'win' if b['reward'] else 'unconfirmed'
    if full:
        if len(states)>cap:return 'limit'
        if len(states)>=6 and all(s==b for s in states[-6:]):return 'stuck'
        return None
    if b['turn']>a['turn']:return 'next_turn'
    if len(states)>=9:return 'limit'
    if len(states)>=3 and states[-1]==states[-2]==states[-3]:return 'stuck'


def reward(states,reason,full=False):
    a,b=states[0],states[-1]
    if reason not in ('death','next_turn','win','limit','stuck','invalid'):raise ValueError(reason)
    if not full and set(b['mobs'])-set(a['mobs']):raise ValueError('Summoning encounter not supported')
    damage=sum(max(0,v-max(b['mobs'].get(k,0),0)) for k,v in a['mobs'].items())
    loss=max(0,a['hp']-b['hp'])
    idle=sum(x==y for x,y in zip(states,states[1:]))
    score=damage-2*loss-2*idle
    if reason=='death':score=-100
    elif reason=='win':score+=20
    elif reason!='next_turn':score=-40-2*idle
    if full:
        if reason=='win':score=100+min(100,b['hp'])-.35*idle
        else:score=-100+40*damage/max(1,sum(a['mobs'].values()))-.35*idle
    return dict(reason=reason,damage=damage,hp_loss=loss,idle=idle,reward=score,
                hp=b['hp'],turn=b['turn'])


def peaks(net,logits):
    # Keep local maxima only, with a fixed support for all optimization steps.
    z=logits.detach().masked_fill(net.grid[:,1]<.12,-1e6)
    local=torch.nn.functional.max_pool2d(z.view(-1,1,54,96),5,1,2).flatten(1)
    return (local==z)&(z>=z.amax(1,keepdim=True)-6.)


def distribution(net,logits,support=None,temp=TEMP):
    # The game blocks button edges on its top bar. No action/hand masks.
    mask=net.grid[:,1]<.12 if support is None else ~support
    return (logits/temp).masked_fill(mask,-1e6).log_softmax(-1)


def policy(net,x,q,indices=None,greedy=False,explore=False,support=None):
    def pick(logits,i):
        if indices is not None:return indices[:,i]
        return logits.argmax(1) if greedy else torch.multinomial(logits.exp(),1).flatten()
    if indices is None:
        h,down,_,_,_=net.visual(x,q)
        down_mask=peaks(net,down) if explore else None
        di=pick(distribution(net,down,down_mask,2.4 if explore else TEMP),0)
    else:di=indices[:,0]
    press=net.grid[di]
    h,down,up,_,_=net.visual(x,q,press)
    if explore:
        if support is None:support=(down_mask,peaks(net,up))
        dl,ul=distribution(net,down,support[0],2.4),distribution(net,up,support[1],1.35)
    else:dl,ul=distribution(net,down),distribution(net,up)
    ui=pick(ul,1)
    chosen=torch.stack([di,ui],1)
    lp=dl.gather(1,di[:,None])+ul.gather(1,ui[:,None])
    return lp.flatten(),chosen,h,(dl,ul)


@torch.inference_mode()
def sample(net,x,q,greedy=False,explore=False):
    if greedy:
        return dict(action=steady_click(net.sample(x,q)[0].cpu().numpy()).tolist())
    lp,idx,h,dist=policy(net,x,q,explore=explore)
    goal=geometry(net.grid[idx].reshape(-1,4))@net.basis
    a=torch.zeros_like(goal)
    for j in range(16):
        a+=net.velocity(a,a.new_full((len(a),1),j/16),goal,h)/16
    action=steady_click(denorm(a.reshape(-1,32,4))[0].cpu().numpy())
    result=dict(idx=idx[0].tolist(),logp=lp.item(),action=action.tolist())
    if explore:result['support']=[(d[0]>-1e5).nonzero().flatten().tolist() for d in dist]
    return result


def model(candidate=None):
    net=selected('supervised').eval().requires_grad_(False)
    if candidate:
        update=torch.load(candidate,map_location='cpu',weights_only=True)
        if update['base']!=base_sha():raise ValueError('Different reference')
        net.load_state_dict(update['model'])
    return net


def base_sha():
    return json.loads((BASE/'selection.json').read_bytes())['sha256']


def vision():
    embed=encoder('cuda')
    proj=projection()
    @torch.no_grad()
    def features(path):
        with Image.open(path) as im:
            x=torch.from_numpy(small(im))[None].cuda()
            q=project(embed([read_rgb(im)]),proj).half()
        return x,q
    return features


def update(net,samples,results,folder,*,wide=False):
    rewards=torch.tensor([r['reward'] for r in results],device='cuda',dtype=torch.float32)
    if len(results)<2 or rewards.std(unbiased=False).item()<1e-6:return dict(skipped='constant reward')
    adv=(rewards-rewards.mean())/rewards.std(unbiased=False)
    x,q=[torch.cat(parts).clone() for parts in zip(*(item['features'] for item in samples))]
    idx=torch.tensor([item['idx'] for item in samples],device='cuda')
    owners=torch.tensor([item['branch'] for item in samples],device='cuda')
    weights=1/owners.bincount()[owners].float()/len(results)
    old=torch.tensor([item['logp'] for item in samples],device='cuda')
    explore='support' in samples[0]
    masks=[None]*len(samples)
    if explore:
        for i,s in enumerate(samples):
            mask=torch.zeros((2,1,5184),dtype=torch.bool,device='cuda')
            for j,ids in enumerate(s['support']):
                assert s['idx'][j] in ids
                mask[j,0,ids]=True
            masks[i]=mask
    def replay(begin=0,end=None):
        # Use the same batch size as the behavior policy to reproduce its log probabilities.
        values=[policy(net,x[i:i+1],q[i:i+1],idx[i:i+1],explore=explore,support=masks[i]) for i in range(begin,end or len(x))]
        return torch.cat([r[0] for r in values]),tuple(torch.cat(parts) for parts in zip(*(r[3] for r in values)))
    with torch.no_grad():
        check,ref=replay()
        if (old-check).abs().max()>.002:raise ValueError('Behavior log probability mismatch')
    for head in ([net.down,net.release] if wide else [net.down[-1],net.release[-1]]):head.requires_grad_(True)
    params=[p for p in net.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=.00008 if wide else .0003,weight_decay=0.)
    history=[]
    for _ in range(6 if wide else 4):
        opt.zero_grad(set_to_none=True)
        total=div=0.
        for start in range(0,len(x),16):
            end=min(start+16,len(x))
            s=slice(start,end)
            lp,dist=replay(start,end)
            ratio=(lp-old[s]).exp()
            rel=adv[owners[s]]
            gain=torch.minimum(ratio*rel,ratio.clamp(.8,1.2)*rel)
            kl=sum((r[s].exp()*(r[s]-d)).sum(1) for r,d in zip(ref,dist))
            loss=((-gain+.04*kl)*weights[s]).sum()
            loss.backward()
            total+=loss.item()
            div+=(kl.detach()*weights[s]).sum().item()
        if wide and div>.008:break
        grad=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        history.append(dict(loss=total,kl=div,grad=grad.item()))
    with torch.no_grad():
        lp,dist=replay()
        kl=sum((r.exp()*(r-d)).sum(1) for r,d in zip(ref,dist))
        mean_kl=(kl*weights).sum().item()
        improvement=((lp-old)*adv[owners]*weights).sum().item()
    info=dict(steps=history,advantage=adv.tolist(),kl=mean_kl,weighted_logp_gain=improvement)
    if not folder:info['skipped']='dry run'
    elif 0<=mean_kl<.03 and improvement>0:
        torch.save(dict(base=base_sha(),model=net.state_dict()),folder/'candidate.pt')
    else:info['skipped']='update guard'
    return info



def run(snapshot,count,seed,shell,*,candidate=None,encode=None,folder=None,greedy=False,wide=False,explore=False,session=None,full=False):
    torch.manual_seed(seed)
    torch.set_num_threads(3)
    net=model(candidate)
    if encode is None:encode=vision()
    if folder is None:folder=OUT/str(time.time_ns())
    folder.mkdir()
    cap=120 if full else 8
    config=dict(snapshot=str(snapshot),seed=seed,base_sha256=base_sha(),group_size=count,
                max_actions=cap,full_combat=full,session=session,
                temperature=TEMP,online=True,prefix=[],branches=[[] for _ in range(count)],
                parent=str(candidate) if candidate else None,greedy=greedy,wide=wide,
                peak_temperatures=[2.4,1.35] if explore and not greedy else None)
    plan=folder/'plan.json'
    atomic(plan,json.dumps(config))
    existing=set(ROOT.glob('run-*'))
    proc=subprocess.Popen([shell,'-NoProfile','-NonInteractive','-File','scripts/sts2_nodes.ps1',
                           '-Snapshot',str(snapshot),'-Plan',str(plan)]+(['-Session',session] if session else []),cwd=DATA_ROOT,
                           creationflags=subprocess.CREATE_NO_WINDOW)
    start=time.monotonic()
    while not (new:=set(ROOT.glob('run-*'))-existing):
        if proc.poll() is not None or time.monotonic()-start>165:raise RuntimeError('Runner did not start')
        time.sleep(.3)
    batch,=new
    print('rollouts',batch,folder,flush=True)
    samples=[]
    results=[]
    for i in range(count):
        d=batch/f'branch-{i+1:02}'
        states=[]
        for t in range(cap+1):
            key=d/f'live-{t}'
            ready=key.with_suffix('.ready')
            until=time.monotonic()+100
            while not ready.exists() or not ready.stat().st_size:
                if (batch/'error.log').exists():raise RuntimeError((batch/'error.log').read_text())
                if proc.poll() is not None or time.monotonic()>until:raise RuntimeError('Rollout timed out')
                time.sleep(.1)
            label='entry' if t==0 else f'action-{t}'
            states.append(read_state(d/(label+'.state')))
            reason=finish(states,full,cap)
            if not reason:
                features=encode(d/(label+'.png'))
                chosen=sample(net,*features,greedy=greedy,explore=explore)
                samples.append(dict(**chosen,features=features,branch=i))
                check=decode(chosen['action'],(0,0,1920,1080))
                if 'rejected' in check or any(chosen['action'][j][1]<.12 for j,e in enumerate(check['events']) if e['kind']!='move'):
                    reason='invalid'
                if not reason:
                    atomic(key.with_suffix('.json'),json.dumps(chosen,allow_nan=False))
                    continue
            answer=dict(finish=reason)
            if reason=='invalid':answer['rejected_action']=chosen
            atomic(key.with_suffix('.json'),json.dumps(answer,allow_nan=False))
            result=reward(states,reason,full)
            result['steps']=t
            results.append(result)
            print('branch',i+1,result,flush=True)
            atomic(folder/'rewards.json',json.dumps(results,indent=2))
            break
    if proc.wait(timeout=90)!=0 or not (batch/'verification.json').exists():raise ValueError('Unverified batch')
    report=json.loads((batch/'verification.json').read_bytes())
    assert report['steps']==[r['steps'] for r in results] and len(results)==count
    assert report['snapshot_sha256']==hashlib.sha256(snapshot.read_bytes()).hexdigest()
    torch.save([dict(s,features=tuple(a.cpu() for a in s['features'])) for s in samples],folder/'rollouts.pt')
    info=dict(skipped='evaluation') if greedy else update(net,samples,results,folder,wide=wide)
    atomic(folder/'result.json',json.dumps(dict(batch=batch.name,rewards=results,update=info,
        game_pid=report.get('game_pid'),session=session,full_combat=full),indent=2,allow_nan=False))
    print(info,flush=True)
    return results,info


DATA_ROOT=ROOT.parents[2]
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--snapshot',type=Path,default=DEMO)
    p.add_argument('--group',type=int,choices=range(2,17),default=6)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--shell',default='pwsh')
    p.add_argument('--turn-only',action='store_true',help='Legacy one-turn diagnostic')
    args=p.parse_args()
    run(args.snapshot.resolve(),args.group,args.seed,args.shell,full=not args.turn_only)
