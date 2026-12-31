import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
from sts2_fork_credit import allocate
from sts2_online_policy import Delta,distribution
from sts2_risk_probe import Trace,choose,state_key,near_miss,attack_choice
from sts2_online_env import ReceiptTimeout
from sts2_visual_margin import MemoryRank
import sts2_online_grpo as grpo

def combat(hp=33,turn=2,energy=1):
    return dict(room='CombatRoom',hp=hp,coord='1,4',dead=False,map=False,floor=5,
        signature=f'state 5 CombatRoom {hp} 0 {turn} {energy} 0|enemy:1:A:32|hand:0:B|NEndTurnButton:EndTurnButton')

class RiskProbe(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(182)
        self.head=Delta()
        h=torch.randn(1,160)
        f=torch.randn(1,5,100)
        f[0,:,-4:]=2*torch.tensor([[.31,.83,.68,.45],[.44,.84,.47,.43],
                         [.31,.82,.65,.43],[.23,.51,.32,.51],[.45,.24,.44,.26]])-1
        p=torch.tensor([[0.,-.6,-1e4,-3.,-4.]])
        lp=distribution(self.head,h,f,p).detach()
        self.a,self.b=[(h,f,p,lp,torch.tensor([i])) for i in (0,1)]
        self.trace=Trace()
        self.trace.records=[(self.a,combat(),combat(energy=0),torch.zeros(1)),
                             (self.a,combat(energy=0),combat(hp=26,turn=3),None)]
    def test_close_deaths_once_per_group(self):
        r=dict(reason='death',floor=9,entry=dict(room='CombatRoom',coord='1,4'),hp_in=29)
        trials=[dict(r,progress=dict(enemy=['1','x',140],fraction=f)) for f in (.49,.48,.77,.96)]
        self.assertTrue(near_miss(r,trials))
        self.assertFalse(near_miss(r,trials[:3]))
        self.assertFalse(near_miss(r,trials[:3]+[dict(trials[3],reason='map_return')]))
        self.assertFalse(near_miss(r,trials[:3]+[dict(trials[3],hp_in=23)]))
        self.assertFalse(near_miss(r,trials[:3]+[dict(trials[3],progress=None)]))
        self.assertFalse(near_miss(r,trials[:3]+[dict(trials[3],progress=dict(enemy=['other'],fraction=.98))]))
        self.assertFalse(near_miss(r,trials[:3]+[trials[1]]))
        c=dict(group=38,head=self.head.state_dict(),result=r,trials=trials,prefix=[[1]],before=dict(rng=dict(seed='lost')))
        s=dict(groups=38,last_combat=c,before='active',pending=dict(branches=['unchanged']))
        self.assertTrue(grpo.queue_near_miss(s))
        self.assertEqual(s['verify']['seed'],'lost')
        self.assertEqual(s['before'],'active')
        self.assertEqual(s['pending']['branches'],['unchanged'])
        del s['verify']
        self.assertFalse(grpo.queue_near_miss(s))
    def test_attack_fork_checks_block_and_validity(self):
        row,env,post,_=self.trace.records[0]
        row[1][0,:2]=row[1][0,[1,0]]
        def try_attack():return attack_choice(self.trace,self.head.state_dict(),self.head)
        self.assertIsNone(try_attack())
        post['signature']=post['signature'].replace(' 0 0|enemy',' 0 5|enemy')
        patch,info=try_attack()
        self.assertEqual(info['mode'],'block_to_attack')
        self.assertEqual(info['choice'],1)
        self.assertEqual(info['state'],state_key(env))
        self.assertEqual(info['unused'],1)
        attack=(self.b,dict(post,signature=post['signature'].replace(' 0 5|',' 1 5|')),post,None)
        self.trace.records.insert(1,attack)
        self.assertIsNone(try_attack())
        self.trace.records.pop(1)
        row[2][0,1]=-1e4
        self.assertIsNone(try_attack())
    def test_same_next_turn(self):
        self.assertEqual(self.trace.next_turn_key(1),state_key(combat(hp=26,turn=3)))
        self.assertIsNone(self.trace.next_turn_key(0))
        self.trace.records.pop()
        self.assertIsNone(self.trace.next_turn_key(1))
    def test_rejoined_turn_never_credits_later_luck(self):
        from sts2_risk_probe import visual_pair
        h,f,_,_,_=self.a
        mem=MemoryRank()
        model=SimpleNamespace(head=self.head,fast=0,rank_memory=mem)
        game=SimpleNamespace(token='mock',pid=0,restore=lambda snap:snap)
        r=dict(entry=dict(room='CombatRoom'),floor=5,hp_in=33,loss=33,returned=False,reason='death')
        task=dict(before={},prefix=[1],result=r,seed='trial',variant='local_rank',near_miss=True,
                  patch=visual_pair(h,f,0,1,.6),baseline=r,paired_prefix=dict(actions=[[1]]),
                  next_turn=state_key(combat(hp=26,turn=3)),
                  proposal=dict(source='risk_probe',state=state_key(combat()),loss=7))
        state=dict(run=0,nodes=1,updates=1,groups=1,completed=0,deaths=1,failures=1,
                   before=None,pending=None,history=[],verify=task)
        def play(*args,trace,**kwargs):
            model.rank_memory.switches=[dict(step=1,key=0,old=0,new=1,boost=1.)]
            trace.records=[(self.b,combat(),combat(energy=0),None),self.trace.records[1]]
            return {},dict(r,returned=True,reason='map_return',loss=7),[self.b],None
        def check():
            if not state.get('verify'):raise InterruptedError
        with patch.object(grpo,'check',check),patch.object(grpo,'save'),patch.object(grpo,'write'),patch('builtins.print'),patch.object(grpo,'episode',side_effect=play) as runner,self.assertRaises(InterruptedError):
            grpo.train(game,model,state)
        self.assertEqual(runner.call_count,1)
        self.assertTrue(state['last_verify']['same_next_turn'])
        self.assertFalse(state['last_verify']['adopted'])
    def test_consensus_requires_direction_and_evidence(self):
        from sts2_grpo_consensus import alternatives
        h,f,p,_,_=self.a
        def choice(gain,votes,prior=p):
            mem=SimpleNamespace(query=lambda *args:torch.tensor([votes]))
            d=torch.zeros_like(p)
            after=d.clone()
            after[0,1]=gain
            return int(dict(alternatives(h,f,prior,d,after,mem))['agree'].argmax())
        evidence=[-.1,.1,0,0,0]
        self.assertEqual(choice(.05,evidence),1)
        self.assertEqual(choice(-.05,evidence),0)
        self.assertEqual(choice(.05,[0.,.1,0,0,0]),0)
        self.assertEqual(choice(.05,[.1,-.1,0,0,0]),0)
        self.assertEqual(choice(.05,evidence,torch.tensor([[0.,-3.,-1e4,-3.,-4.]])),0)
        self.assertEqual(choice(.05,evidence,torch.tensor([[0.,-1e4,-1e4,-3.,-4.]])),0)
    def test_consensus_fork_uses_only_frozen_scores(self):
        from sts2_grpo_consensus import propose
        h,f,p,_,_=self.a
        class Promoted(Delta):
            def forward(self,x,y):
                return p.new_tensor([[0.,.10,0.,0.,0.]])
        combat_record=dict(branches=grpo.pack([[self.a],[self.b],[self.b],[self.b]]),
                           scores=[-5,10,10,10],head=self.head.state_dict())
        self.assertIsNone(propose(self.trace,combat_record,self.head))
        class Weak(Delta):
            def forward(self,x,y):
                return p.new_tensor([[0.,.01,0.,0.,0.]])
        self.assertIsNone(propose(self.trace,combat_record,Weak()))
        proposed=propose(self.trace,combat_record,Promoted())
        self.assertEqual(proposed[1]['matcher'],'consensus')
        self.assertEqual(proposed[1]['choice'],1)
        self.assertEqual(proposed[1]['frame'],1)
        self.assertEqual(proposed[1]['loss'],7)
        self.assertEqual(float(p[0,0]),0.)
    def test_state_credit_across_different_prefixes(self):
        from sts2_state_credit import labels,comparisons,preferences,propose
        meta=labels(self.trace)
        self.assertEqual(meta[0]['turn_loss'],7)
        self.assertEqual(meta[0]['damage'],0)
        tag=meta[0]
        other=dict(tag,after='different',next_turn='better')
        rows=[[self.a],[self.a,self.b]]
        tags=[[tag],[None,other]]
        end=dict(reason='map_return',returned=True,hp_out=12,entry='combat',floor=5,hp_in=33)
        results=[end,dict(end,hp_out=28)]
        matches=comparisons(rows,tags,results)
        self.assertEqual(preferences(matches),[(0,1,0,1.)])
        record=dict(matched=matches,branches=grpo.pack(rows))
        patch,info=propose(self.trace,record,self.head)
        self.assertTrue(torch.equal(patch[2],self.b[1][:,1]))
        self.assertEqual(info['outcome_gap'],16)
        self.assertEqual(info['frame'],1)
        self.assertEqual(info['matcher'],'state_credit')
        for changed in (dict(other,key='wrong'),dict(other,after=tag['after']),
                        dict(other,next_turn=tag['next_turn'])):
            self.assertFalse(comparisons(rows,[[tag],[None,changed]],results))
        self.assertFalse(comparisons(rows,tags,[end,dict(end,hp_out=14)]))
        self.assertFalse(comparisons(rows,tags,[end,dict(end,hp_out=28,floor=9)]))
        self.assertFalse(comparisons(rows,tags,[end,dict(end,reason='stuck',returned=False)]))
        self.assertFalse(comparisons(rows+[[self.a]],tags+[[tag]],results+[dict(end,hp_out=29)]))
        self.assertFalse(comparisons(rows,[None,None],results))
    def test_local_return_must_match_control(self):
        from sts2_risk_probe import visual_pair
        h,f=self.a[:2]
        local=visual_pair(h,f,0,1,.6)[:4]
        patch,info=self.trace.anchor(local,dict(frame=1),self.head)
        self.assertEqual(info['state'],state_key(combat()))
        self.assertEqual(info['matcher'],'local_return')
        self.assertTrue(bool(patch[4][0]))
        self.assertIsNone(self.trace.anchor(local,dict(frame=4),self.head))
        self.trace.records[0]=(self.b,combat(),combat(energy=0),None)
        self.assertIsNone(self.trace.anchor(local,dict(frame=1),self.head))
    def test_transfer_fit_gives_opposite_pair_opposite_scores(self):
        from sts2_transfer_rank import fit
        h,f,_,_,_=self.a
        for kind in ['target','appearance','interaction']:
            plus=fit([(h[0],f[0],0,1,0.)],[1.],kind)
            minus=fit([(h[0],f[0],1,0,0.)],[1.],kind)
            a,b=plus(h[0],f[0]),minus(h[0],f[0])
            self.assertTrue(torch.allclose(a,-b))
            self.assertGreater(a[0],a[1])
    def test_local_risk(self):
        class Model:
            def __init__(self,delta):self.delta=delta
            def __call__(self,*args):return self.delta
            def estimate(self,delta):return None,torch.tensor([[6.,6.-delta,0.,0.,0.]])
        def fit(values):
            return choose(self.trace,list(map(Model,values)),self.head,self.head)
        patch,info=fit([4,4.2,4.6])
        self.assertEqual(info['turn'],2)
        self.assertEqual(info['loss'],7)
        self.assertEqual(info['state'],state_key(combat()))
        evidence=self.trace.diagnose(patch,info['state'],self.head,[])
        self.assertTrue(evidence['available'])
        self.assertEqual(evidence['pixels'],[0.,0.])
        self.assertAlmostEqual(evidence['gap'],.6,places=5)
        self.assertEqual(evidence['source'],0)
        self.assertEqual(evidence['target'],1)
        self.assertIsNone(self.trace.diagnose(patch,'missing',self.head,[]))
        retry=self.trace.relocate(patch,info,self.head)
        self.assertEqual(retry[1]['frame'],1)
        self.assertIsNone(self.trace.relocate(patch,dict(info,state='other'),self.head))
        mem=MemoryRank(patch)
        self.assertEqual(int(mem(*self.a[:3],torch.zeros(1,5)).argmax()),1)
        self.assertIsNone(fit([4,4,-1]))
        self.trace.records.pop()
        self.assertIsNone(fit([4,4,4]))
    def test_key_and_receipt(self):
        change=[dict(step=1,new=0)]
        key=state_key(combat())
        self.assertTrue(self.trace.matches(change,key))
        self.assertTrue(self.trace.matched_control(key,self.a[1][0,0]))
        self.assertFalse(self.trace.matched_control(key,self.a[1][0,1]))
        self.assertFalse(self.trace.matches(change,state_key(combat(hp=30))))
        self.assertFalse(self.trace.matches([dict(step=1,new=1)],key))
        self.assertFalse(self.trace.matches(change*2,key))
        self.trace.records[0][2].update(stale=True)
        self.assertFalse(self.trace.matches(change,key))
        self.assertFalse(Trace.progress(combat(),dict(combat(),signature=combat()['signature']+'|card:anim')))
    def test_reordered_pair_and_rejected_command(self):
        h,f,p,_,_=self.a
        patch=[torch.nn.functional.normalize(h),f[:,0],f[:,1],torch.ones(1)]
        mem=MemoryRank(patch+[torch.ones(1,dtype=torch.bool)])
        x=torch.randn_like(h)
        x=x-(x@h.T)/(h@h.T)*h
        x=h+.6*x/x.norm()*h.norm()
        p=torch.tensor([[0.,-4.,-3.2,-1e4,-1e4]])
        g=f[:,[0,2,1,3,4]]
        d=torch.zeros_like(p)
        self.assertEqual(MemoryRank(patch)(x,g,p,d).argmax(),0)
        self.assertEqual(mem(x,g,p,d).argmax(),0)
        mem=MemoryRank().merged(mem.store,probe=True)
        self.assertEqual(mem(x,g,p,d).argmax(),2)
        mem.reject_frame()
        self.assertFalse(mem.switches or mem.used or mem.calls)
        off=g.clone()
        off[0,2,-4]+=.04
        self.assertEqual(mem(x,off,p,d).argmax(),0)
        self.assertEqual(mem(x,g,p,d).argmax(),2)
        self.assertEqual(mem(x,g,p,d).argmax(),0)
        mem.reject_frame()
        self.assertEqual(mem.switches[0]['step'],2)
        self.assertEqual(mem(x,g,p,d).argmax(),0)
        self.assertEqual(mem.merged(patch).store[-1].tolist(),[True,False])
    def test_turn_loss_excludes_rejected_command(self):
        self.assertEqual(self.trace.turn_loss([dict(step=1)]),7)
        self.assertIsNone(self.trace.turn_loss([]))
        self.trace.records.pop()
        self.assertIsNone(self.trace.turn_loss([dict(step=1)]))
        self.trace.append(self.a,dict(env=dict(combat(energy=0),stale=True)),dict(env=combat(hp=31,turn=3)))
        self.assertEqual(self.trace.turn_loss([dict(step=1)]),2)
    def test_replay_uses_only_predecision_context(self):
        mem=MemoryRank()
        net=SimpleNamespace(recent=[],prev=None)
        model=SimpleNamespace(head=self.head,rank_memory=mem,large=net)
        t=self.trace
        t.collect=True
        t.prepare(model)
        t.executed([1])
        net.recent=[(torch.ones(1),torch.zeros(1))]
        mem.used.add(0)
        t.prepare(model)
        t.executed([2])
        net.recent.append((torch.ones(1)*2,torch.ones(1)))
        prefix=t.fork(dict(frame=2,state=state_key(combat(energy=0))))
        self.assertEqual(prefix['actions'],[[1]])
        net.recent.clear()
        mem.reset()
        replay=Trace(replay=prefix)
        replay.prepare(model)
        self.assertEqual(len(net.recent),1)
        self.assertEqual(net.prev.item(),1)
        self.assertEqual(mem.used,{0})
        with self.assertRaises(ValueError):t.fork(dict(frame=2,state='wrong'))
    def test_only_count_comparable_risk_results(self):
        from sts2_online_report import risk_summary
        proposal=dict(source='risk_probe',state='same')
        base=dict(hp_out=38,returned=True,reason='map_return')
        miss=dict(group=37,seed='s',floor=6,proposal=proposal,matched_state=False,
            switches=[],baseline=base,after=base,paired='equal',adopted=False)
        win=dict(miss,proposal=dict(proposal,matcher='paired'),matched_state=True,
            switches=[dict(step=18)],after=dict(base,hp_out=43),paired='better',adopted=True)
        result=risk_summary([miss,win,dict(win),dict(miss,proposal=None)])
        self.assertEqual(result['attempts'],2)
        self.assertEqual(result['matched'],1)
        self.assertEqual(result['hp_gains'],[5])
        self.assertEqual(result['adopted'],1)
    def test_counterexample_is_not_boosted_training_data(self):
        from sts2_online_report import paired_observation,risk_summary
        baseline=dict(hp_out=28,hp_in=57,returned=True,reason='map_return',floor=6,entry={})
        row=dict(group=37,seed='s',floor=6,proposal=dict(source='risk_probe',turn=4,loss=23),
            matched_state=True,paired='worse',turn_loss=20,adopted=False,baseline=baseline,
            after=dict(baseline,hp_out=20),replayed=14,switches=[dict(step=1,old=0,new=1,boost=1.5)])
        sample=list(self.b)
        sample[2]=sample[2].clone()
        sample[2][0,1]+=1.5
        state=dict(last_verify=row,last_verify_rows=grpo.pack([[sample]]))
        example=paired_observation(state)
        self.assertEqual((example['turn_gain'],example['hp_gain']),(3,-8))
        self.assertTrue(torch.allclose(example['prior'],self.b[2]))
        self.assertEqual(risk_summary([row,row])['reversals'],1)
        row['matched_state']=False
        self.assertIsNone(paired_observation(state))
    def test_main_run_denominator(self):
        from sts2_online_report import main_runs
        start=dict(seed='a',event='play',floor=1,reason='map_return')
        death=dict(start,floor=2,reason='death')
        win=dict(death,reason='act1_complete')
        report=main_runs([start,death,death,dict(win,event='verify'),dict(win,seed='b'),
                          dict(start,seed='c'),dict(win,seed='c'),dict(start,seed='d')])
        self.assertEqual([report[k] for k in ('finished','excluded','deaths','wins')],[2,2,1,1])
    def test_fork_credit(self):
        weights=torch.tensor([.25]*4)
        adv=torch.tensor([-1.,-1.,1.,1.])
        credit,count=allocate([[self.a,self.a],[self.a,self.b]],[5,10],weights,adv,.5)
        self.assertEqual(count,1)
        self.assertEqual(credit.tolist(),[-.5,-1.5,.5,1.5])
        unchanged,n=allocate([[self.a,self.a],[self.a,self.a]],[5,10],weights,adv,.5)
        self.assertEqual(n,0)
        self.assertTrue(torch.equal(unchanged,adv))
    def test_distinct_alternative_margin(self):
        from sts2_fork_credit import margins
        from sts2_online_rank import pack
        row=pack([[self.a]])[0]
        def prefer(h,f):return torch.tensor([[0.,.75,1e5,0.,0.]])
        results=margins(self.head,prefer,row)
        self.assertEqual(results[0]['candidate'],1)
        self.assertAlmostEqual(results[0]['shift'],.75)
        self.assertFalse(results[0]['switched'])
        self.assertEqual(margins(self.head,self.head,row)[0]['shift'],0.)
    def test_timeout_uses_last_commit(self):
        class Ctx:
            def __enter__(self):return SimpleNamespace(token='mock',pid=1)
            def __exit__(self,*args):pass
        actor=SimpleNamespace(reset=lambda:None)
        restored={'counter':10}
        with patch.object(grpo,'exclusive',return_value=Ctx()),patch.object(grpo,'check'),patch.object(
                grpo,'train',side_effect=[ReceiptTimeout('test'),None]) as trainer,patch.object(
                grpo,'load',return_value=restored),patch.object(grpo.time,'sleep'),patch.object(
                grpo,'boss_retest'),patch('sts2_winner_policy.trial'),patch('sts2_online_probe.run_cases'),patch(
                'sts2_online_env.game_exited',return_value=True):
            grpo.run_session(actor,{'counter':11})
            self.assertIs(trainer.call_args.args[2],restored)
            self.assertEqual(trainer.call_count,2)

if __name__=='__main__':unittest.main()
