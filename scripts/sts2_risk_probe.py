"""One experimental drag per restored node. Outcome labels stay outside the actor."""
import hashlib,json
import torch
import torch.nn.functional as F
from sts2_frame import open_frame
from sts2_bbm import gestures,directed
from sts2_turn_watch import parse
from sts2_visual_margin import MemoryRank,distance
from sts2_online_policy import Delta,small

def state_key(env):
    """Match the pre-intervention combat, ignoring animated UI and the mouse."""
    state=parse(env)
    if not state:return None
    key=[env['coord'],state,env.get('playerGold'),env.get('potions')]
    return hashlib.sha256(json.dumps(key,sort_keys=True).encode()).hexdigest()

def near_miss(result,trials):
    """Only compare progress on the same enemies with a known initial HP."""
    if (result.get('reason')!='death' or result.get('floor',18)>17 or
        (result.get('entry') or {}).get('room')!='CombatRoom' or len(trials)!=4):return False
    progress=[]
    enemy=None
    for t in trials:
        info=t.get('progress') or {}
        if (t.get('reason')!='death' or not info.get('enemy') or
            any(t.get(k)!=result.get(k) for k in ('entry','floor','hp_in'))):return False
        if enemy is not None and info['enemy']!=enemy:return False
        enemy=info['enemy']
        if not 0<=info.get('fraction',-1)<=1:return False
        progress.append(info['fraction'])
    return max(progress)>=.85

def visual_pair(h,f,j,k,gap):
    return [F.normalize(h).clone(),f[:,j].clone(),f[:,k].clone(),torch.tensor([gap+.45]),
            torch.ones(1,dtype=torch.bool)]

def unused_attacks(records,index):
    """Estimate whether a different play can add an attack, not just reorder it."""
    (_,f,p,_,_),env,_,_=records[index]
    start=parse(env)
    seen=[]
    for k in (gestures(f)[0]&directed(f)[0]&(p[0]>-100)).nonzero().flatten().tolist():
        point=f[0,k,-4:-2]
        if all(((point-x)*point.new_tensor([960,540])).norm()>45 for x in seen):
            seen.append(point)
    remaining=len(seen)
    for (_,features,_,_,j),before,after,_ in records[index+1:]:
        a,b=parse(before),parse(after)
        if not a or not b or a['turn']!=start['turn'] or b['turn']!=start['turn']:break
        if (gestures(features)[0,int(j)] and directed(features)[0,int(j)] and
            (a['energy']!=b['energy'] or a['enemies']!=b['enemies'])):remaining-=1
    return max(0,remaining)

@torch.no_grad()
def attack_choice(trace,previous,head):
    """Propose a directed drag on a lost control. Never replace an action in live play."""
    old=Delta()
    old.load_state_dict(previous)
    device=next(head.parameters()).device
    best=None
    for i,((h,f,p,_,idx),env,post,_) in enumerate(trace.records):
        a,b=parse(env),parse(post)
        if not a or not b or a['turn']!=b['turn'] or not trace.progress(env,post):continue
        j=int(idx)
        valid=gestures(f)[0] & (p[0]>-100)
        targets=directed(f)[0]
        if not valid[j] or not (valid&targets).any():continue
        # Non-targeted powers and draw effects should not be mistaken for block.
        block=b['shield']-a['shield']
        if not targets[j] and (block<=0 or a['enemies']!=b['enemies']):continue
        unused=unused_attacks(trace.records,i)
        if not targets[j] and not unused:continue
        loss=trace.turn_loss([dict(step=i+1)])
        if loss is None:continue
        cur=head(h.to(device),f.to(device))[0].cpu()
        z=p[0]+cur
        if int(z.argmax())!=j:continue
        delta=cur-old(h,f)[0]
        for k in (valid&targets).nonzero().flatten().tolist():
            if j==k or distance(f[0,j],f[0,k])<65:continue
            if targets[j]:
                # Different release target with the same card, or different
                # card. Avoid switching two copies with indistinguishable features.
                if (F.cosine_similarity(f[:,j,:96],f[:,k,:96]).item()>.97 and
                    (f[0,j,-2:]-f[0,k,-2:]).norm()<.08):continue
                mode='alternate_attack'
            else:mode='block_to_attack'
            gap=float(z[j]-z[k])
            shift=float(delta[k]-delta[j])
            if gap>4.5 or shift<-.20:continue
            # Prefer replacing block on a turn ending in death, or when the
            # control took no damage. Only the full paired outcome earns credit.
            lethal=loss>=a['hp']
            score=(2. if not targets[j] else 0.)+1.5*lethal+.45*(loss==0)+.18*a['turn']+6*shift-.55*gap
            info=dict(source='risk_probe',matcher='attack',mode=mode,frame=i+1,turn=a['turn'],
                      gap=gap,grpo_shift=shift,loss=loss,state=state_key(env),choice=k,score=score,unused=unused)
            trace.evidence.append(info)
            if best and score<=best[0]:continue
            patch=visual_pair(h,f,j,k,gap)
            mem=MemoryRank().merged(patch,probe=True)
            for sample,*_ in trace.records[:i+1]:
                u,v,w,_,_=sample
                mem(u,v,w,head(u.to(device),v.to(device)).cpu())
            if not mem.switches or (mem.switches[0]['step'],mem.switches[0]['new'])!=(i+1,k):continue
            best=score,patch,info
    return best[1:] if best else None

@torch.no_grad()
def choose(trace,heads,prior_head,current_head):
    """Use actual damage to locate decisions. Test one alternative, never force a win."""
    best=None
    for i,(row,env,post,image) in enumerate(trace.records):
        if image is None:continue
        start=parse(env)
        if not start or not trace.progress(env,post):continue
        # Only credit HP lost during enemy response, not self-damage on a card.
        loss=trace.turn_loss([dict(step=i+1)])
        if loss is None or loss<3:continue
        h,f,p,lp,idx=row
        j=int(idx)
        xy=(f[:,:,-4:]+1)/2
        visible=gestures(f)[0] & (p[0]>-100)
        if not visible[j] or visible.sum()<2:continue
        device=next(current_head.parameters()).device
        old=prior_head(h,f)[0]
        cur=current_head(h.to(device),f.to(device))[0].cpu()
        z=p[0]+cur
        if int(z.argmax())!=j:continue
        risks=torch.stack([net.estimate(net(image,xy))[1][0] for net in heads])
        if not torch.isfinite(risks).all():continue
        for k in visible.nonzero().flatten().tolist():
            if k==j or distance(f[0,k],f[0,j])<65:continue
            gap=float(z[j]-z[k])
            gain=float((cur[k]-cur[j])-(old[k]-old[j]))
            savings=risks[:,j]-risks[:,k]
            trace.evidence.append(dict(frame=i+1,turn=start['turn'],hp_drop=loss,choice=k,
                gap=gap,shift=gain,estimates=savings.tolist()))
            # Require agreement, plus a positive GRPO shift or a strong risk estimate.
            if gap>2.4 or float(savings.min())<.35:continue
            if float(savings.mean())<(1. if gain>0 else 2.):continue
            if gain<-.05:continue
            merit=min(loss,float(savings.mean()))+.2*min(loss,15)+8*gain-.6*gap
            if best is not None and merit<=best[0]:continue
            patch=visual_pair(h,f,j,k,gap)
            # Check that the visual key actually fires on this step and nowhere earlier.
            mem=MemoryRank().merged(patch,probe=True)
            for sample,*_ in trace.records[:i+1]:
                a,b,c,_,_=sample
                mem(a,b,c,current_head(a.to(device),b.to(device)).cpu())
            if not mem.switches or (mem.switches[0]['step'],mem.switches[0]['new'])!=(i+1,k):continue
            info=dict(source='risk_probe',matcher='paired_intervention',frame=i+1,gap=gap,grpo_shift=gain,loss=loss,
                      expected_savings=savings.tolist(),turn=start['turn'],state=state_key(env))
            best=merit,patch,info
    return best[1:] if best else None

class Trace:
    def __init__(self,collect=False,replay=None,*,images=True):
        self.collect=collect
        self.images=images
        self.replay=replay
        self.actions=[]
        self.contexts=[]
        self.records=[]
        self.evidence=[]

    def prepare(self,model):
        if self.replay and not self.records:
            # Resume the actor's own short visual history at the fork. No
            # game data and no future observations enter this context.
            device=next(model.head.parameters()).device
            model.large.recent=[(a.to(device),b.to(device)) for a,b in self.replay['context']]
            model.large.prev=model.large.recent[-1][0] if model.large.recent else None
            model.rank_memory.used=set(self.replay['used'])
        if self.collect:
            self.context=(list(model.large.recent),sorted(model.rank_memory.used))

    def executed(self,action):
        if self.collect:
            self.actions.append(action)
            self.contexts.append(self.context)

    def fork(self,proposal):
        i=proposal['frame']-1
        if not 0<=i<len(self.actions) or state_key(self.records[i][1])!=proposal['state']:
            raise ValueError('Invalid visual fork')
        context,used=self.contexts[i]
        return dict(actions=self.actions[:i],used=used,
            context=[(a.detach().cpu().clone(),b.detach().cpu().clone()) for a,b in context])

    def append(self,row,before,after):
        image=None
        # Online.cs marks the rejected *previous* command stale. Its replacement
        # observation is current when the following command succeeds.
        env=dict(before['env'],stale=False)
        if self.collect and self.images and parse(env) and gestures(row[1])[0,int(row[4])]:
            with open_frame(before['png']) as im:image=torch.from_numpy(small(im))[None]
        self.records.append((row,env,after['env'],image))

    def turn_loss(self,changes):
        if len(changes)!=1:return None
        i=changes[0]['step']-1
        if not 0<=i<len(self.records):return None
        start=parse(self.records[i][1])
        if not start:return None
        for _,a,b,_ in self.records[i:]:
            sa,sb=parse(a),parse(b)
            if not sa or sa['turn']!=start['turn']:break
            if b['dead'] or (sb and sb['turn']==sa['turn']+1):
                return sa['hp']-b['hp']
        return None

    def next_turn_key(self,step):
        if not 1<=step<=len(self.records):return None
        a=parse(self.records[step-1][1])
        if not a:return None
        for _,_,post,_ in self.records[step-1:]:
            b=parse(post)
            if not b:return None
            if b['turn']!=a['turn']:
                return state_key(post) if b['turn']==a['turn']+1 else None
        return None

    def propose(self,previous,head):
        from sts2_risk_select import TRIALS,load
        if not previous or not (TRIALS/'selection.json').exists():return None
        names=json.loads((TRIALS/'selection.json').read_bytes())['members']
        prior=Delta()
        prior.load_state_dict(previous)
        return choose(self,[load(k,'cpu') for k in names],prior,head)

    def matches(self,changes,key):
        if len(changes)!=1 or not key:return False
        i=changes[0]['step']-1
        if not 0<=i<len(self.records):return False
        row,env,post,_=self.records[i]
        return (state_key(env)==key and int(row[4])==changes[0]['new']
                and self.progress(env,post))

    @torch.no_grad()
    def diagnose(self,patch,key,head,changes):
        """Post-hoc only. Locate drift between a proposed and executed gesture."""
        h0,lo,hi=patch[:3]
        for i,((h,f,p,_,idx),env,post,_) in enumerate(self.records,1):
            if state_key(env)!=key:continue
            xy=f[0]
            a,b=(int(distance(xy,x[0]).argmin()) for x in (lo,hi))
            device=next(head.parameters()).device
            z=(p+head(h.to(device),f.to(device)).cpu())[0]
            change=next((x for x in changes if x['step']==i),None)
            if change and change['new']==b:z[b]-=change['boost']
            before,after=parse(env),parse(post)
            return dict(step=i,source=a,target=b,chosen=int(idx),gap=float(z[a]-z[b]),
                available=bool(a!=b and gestures(xy[b]) and p[0,b]>-100),
                sim=float(F.cosine_similarity(h,h0)),
                features=[float(F.cosine_similarity(xy[k:k+1,:96],x[:,:96])) for k,x in ((a,lo),(b,hi))],
                pixels=[float(distance(xy[k],x[0])) for k,x in ((a,lo),(b,hi))],
                shield_delta=after['shield']-before['shield'] if after else None,
                progressed=self.progress(env,post))
        return None

    @staticmethod
    def progress(env,post):
        if post.get('stale'):return False
        a,b=parse(env),parse(post)
        if not a:return False
        if not b:return 'reward:' in post['signature'] or post['dead']
        return any(a[k]!=b[k] for k in ('cards','energy','enemies','shield','turn'))

    def matched_control(self,key,expected):
        for row,env,post,_ in (self.records[:1] if self.replay else self.records):
            if state_key(env)!=key:continue
            selected=row[1][0,int(row[4])]
            return bool(distance(selected,expected)<55 and self.progress(env,post))
        return False

    @torch.no_grad()
    def anchor(self,patch,proposal,head):
        """Bind a historical suggestion to an actually executed control drag."""
        i=proposal.get('frame',0)-1
        if not 0<=i<len(self.records):return None
        (h,f,p,_,idx),env,post,_=self.records[i]
        key=state_key(env)
        if not key or not self.progress(env,post):return None
        a=int(idx)
        if not gestures(f)[0,a] or distance(f[0,a],patch[1][0])>=45:return None
        device=next(head.parameters()).device
        delta=head(h.to(device),f.to(device)).cpu()
        mem=MemoryRank().merged(patch,probe=True)
        mem(h,f,p,delta)
        if not mem.switches or mem.switches[0]['old']!=a:return None
        b=mem.switches[0]['new']
        if distance(f[0,b],f[0,a])<65:return None
        gap=float((p+delta)[0,a]-(p+delta)[0,b])
        info=dict(proposal,source='risk_probe',matcher='local_return',state=key,choice=b,
                  gap=gap,turn=parse(env)['turn'],loss=self.turn_loss([dict(step=i+1)]))
        self.evidence.append(info)
        return visual_pair(h,f,a,b,gap),info

    def relocate(self,patch,proposal,head):
        """Recover an untested hypothesis on a new, independent control."""
        diagnostic=self.diagnose(patch,proposal['state'],head,[])
        if not diagnostic or not diagnostic['available'] or not diagnostic['progressed']:return None
        if diagnostic['source']!=diagnostic['chosen'] or max(diagnostic['pixels'])>14:return None
        if min(diagnostic['features'])<.965:return None
        i=diagnostic['step']-1
        loss=self.turn_loss([dict(step=i+1)])
        if loss is None or loss<3:return None
        h,f,_,_,_=self.records[i][0]
        updated=[F.normalize(h),f[:,diagnostic['source']].clone(),f[:,diagnostic['target']].clone(),
                 patch[3],torch.ones(1,dtype=torch.bool)]
        return updated,dict(proposal,frame=i+1,loss=loss,matcher='prefix',control_gap=diagnostic['gap'])
