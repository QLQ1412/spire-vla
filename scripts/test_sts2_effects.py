import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
import torch
from sts2_online_rank import pack
from sts2_online_policy import Delta,distribution
from sts2_visual_effects import Effect,upgrades,examples,propose,train_past
from sts2_risk_probe import Trace
from test_sts2_risk_probe import combat
from sts2_paired_rank import Preference,held_out
from sts2_adapt_risk import partition


class EffectsTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        self.h=torch.randn(1,160)
        self.f=torch.randn(1,5,100)
        self.f[0,:,-4:]=2*torch.tensor([[.32,.85,.47,.44],[.56,.83,.68,.41],
            [.63,.82,.66,.41],[.11,.2,.11,.2],[.78,.88,.71,.35]])-1
        self.p=torch.tensor([[0.,-.7,-1e4,-1.,-1e4]])
        self.head=Delta()
        self.lp=distribution(self.head,self.h,self.f,self.p).detach()
        self.a=(self.h,self.f,self.p,self.lp,torch.tensor([0]))
        self.b=(*self.a[:4],torch.tensor([1]))
        self.models=[lambda h,f,p:torch.tensor([[[0.,5.],[7.,5.],[12.,12.],[20.,20.],[9.,5.]]])]*2

    def test_visual_gain_must_be_supported(self):
        def choices(models,p):
            return [k for k,_ in upgrades(models,self.h,self.f,p,p,0)]
        self.assertEqual(choices(self.models,self.p),[1])
        p=self.p.clone()
        p[0,1]=-4
        self.assertEqual(choices(self.models,p),[])
        self.assertEqual(choices([self.models[0],lambda *a:torch.zeros(1,5,2)],self.p),[])
        risk=self.models[0](None,None,None)
        risk[0,1,1]=1
        self.assertEqual(choices([self.models[0],lambda *a:risk],self.p),[])

    def test_observed_effects_and_replay_deduplication(self):
        a=dict(key='k',after='a',damage=0,block=5)
        b=dict(key='k',after='b',damage=7,block=5)
        d=dict(seed='held',labels=[[a],[a],[b]],branches=pack([[self.a],[self.a],[self.b]]))
        rows=examples({1:d})
        self.assertEqual(len(rows),2)
        for mode in ('source','factor','set'):
            model=Effect(rows,mode)
            pred=model(*self.a[:3])
            self.assertGreater(pred[0,1,0],pred[0,0,0])
            self.assertEqual(pred.shape,(1,5,4))
            perm=[2,1,4,0,3]
            z=model(self.h,self.f[:,perm],self.p[:,perm])
            self.assertTrue(torch.allclose(z,pred[:,perm],atol=1e-5))
        # Enough samples in aggregate, but only one eligible earlier seed.
        data={i:dict(d,seed='past' if i<60 else 'held' if i<120 else 'future') for i in range(180)}
        self.assertIsNone(train_past(data,'held',120))

    def test_paired_critic_reversibility(self):
        evidence=dict(outcome='better',seed='s',control=0,alternative=1,verified_twice=True,
                      visual=self.h,candidates=self.f)
        positive=Preference([evidence])(self.h,self.f)
        negative=Preference([dict(evidence,outcome='worse')])(self.h,self.f)
        self.assertTrue(torch.equal(positive,-negative))
        self.assertEqual(held_out([evidence],True,False)['n'],0)

    def test_transfer_nominates_one_experiment(self):
        trace=Trace()
        trace.records=[(self.a,combat(),combat(energy=0),None),
                       (self.a,combat(energy=0),combat(hp=23,turn=3),None)]
        with patch('sts2_grpo_ablation.groups',return_value={}),patch('sts2_visual_effects.train_past',return_value=self.models):
            store,info=propose(trace,self.head,'new',20)
        self.assertEqual(info['matcher'],'visual_effect')
        self.assertEqual(info['choice'],1)
        self.assertTrue(torch.equal(store[2],self.f[:,1]))
        self.assertEqual(info['loss'],10)

    def test_adaptation_boundaries(self):
        self.assertEqual([partition(i) for i in (4,5,14,15,19,20,24,25)],
                         [None,'train','train','val','val','test','test',None])

    def test_winner_rank_invariant_and_abstains(self):
        from sts2_winner_policy import Winner,changed_steps
        with torch.inference_mode():
            actors=[tuple(t.clone() for t in row) for row in (self.a,self.b)]
        self.assertEqual(changed_steps(actors,self.head),[2])
        model=Winner(pack([[self.b]])[0],self.head)
        score=model.scores(self.h,self.f,self.p,self.p)
        self.assertEqual(int(score.argmax()),1)
        self.assertTrue(torch.equal(score[:,2:],self.p[:,2:]))
        order=[1,3,4,2,0]
        p=self.p[:,order]
        self.assertTrue(torch.allclose(model.scores(self.h,self.f[:,order],p,p),score[:,order]))
        self.assertTrue(torch.equal(model.scores(-self.h,self.f,self.p,self.p),self.p))
        masked=self.p.clone()
        masked[0,1]=-1e4
        self.assertTrue(torch.equal(model.scores(self.h,self.f,masked,masked),masked))
        click=self.p.clone()
        click[0,3]=1.
        self.assertTrue(torch.equal(model.scores(self.h,self.f,click,click),click))

    def test_winner_assessment_matches_state_before_action(self):
        from sts2_winner_policy import diagnose,winner_index
        label=dict(key='same',turn=2,after='ok')
        original=dict(floor=17,entry=1,hp_in=80)
        trial=dict(original,returned=True)
        d=dict(result=original,trials=[trial,dict(trial,hp_in=76)],scores=[2,10],
               labels=[[label]],branches=pack([[self.b]]))
        self.assertEqual(winner_index(d),0)
        report=diagnose(d,[self.a,self.b],[dict(label,after='other'),dict(label,key='different')])
        self.assertEqual(report['matched'],1)
        self.assertEqual(report['agree'],0)
        self.assertTrue(report['first_difference']['available'])

    def test_battle_candidate_requires_two_rescues_and_does_not_change_rng(self):
        from sts2_winner_policy import accepted,schedule,Winner
        original=dict(floor=17,entry=dict(room='CombatRoom'),hp_in=80,reason='death',returned=False)
        win=dict(original,reason='act1_complete',returned=True)
        labels=[dict(turn=i,key=i,after=i+1,damage=1,block=0) for i in range(3)]
        d=dict(result=original,trials=[win],scores=[100],labels=[labels],branches=pack([[self.b]*3]),
               prefix=[[0]],greedy=pack([[self.a]]),seed='A',group=6)
        old=torch.get_rng_state()
        task=schedule(d,self.head)
        self.assertTrue(torch.equal(torch.get_rng_state(),old))
        self.assertIsNone(schedule(dict(d,result=win),self.head))
        net=Winner.restore(task['candidate_rank'])
        z=net.scores(self.h,self.f,self.p,self.p)
        self.assertEqual(int(z.argmax()),1)
        self.assertTrue(torch.allclose(distribution(self.head,self.h,self.f,self.p+(z-self.p)),
                                       (z/1.3).log_softmax(-1)))
        good=dict(kind='winner',result=win,switches=[2])
        control=dict(kind='control',result=original,switches=[])
        self.assertTrue(accepted([good,control,good]))
        self.assertFalse(accepted([good,control]))
        self.assertFalse(accepted([good,dict(control,result=win),good]))
        self.assertFalse(accepted([good,control,dict(good,switches=[])]))
        self.assertFalse(accepted([good,control,dict(good,result=dict(win,hp_in=81))]))

    def test_cost_filter_abstains_on_uncertain_or_high_cost(self):
        from sts2_card_cost import affordable
        probs=torch.tensor([[.01,.98,.01],[.5,.48,.02],[.01,.05,.94]])
        self.assertTrue(affordable(probs,0,1,1))
        self.assertFalse(affordable(probs,0,1,0))
        self.assertFalse(affordable(probs,0,2,1))
        self.assertFalse(affordable(probs,1,0,1))

    def test_delayed_cost_correction_does_not_look_ahead(self):
        from sts2_cost_transfer import adapt
        x=torch.tensor([[1.,0],[1.,0],[0.,1],[1.,0]])
        y=torch.tensor([1,2,2,1])
        p=torch.tensor([[.6,.4,0],[.6,.4,0],[.6,.4,0],[.99,.01,0]])
        choice=adapt(p,x,(x,y),chronological=True)
        self.assertEqual(choice.tolist(),[0,1,0,0])

    def main_trace(self):
        trace=Trace(collect=True,images=False)
        first=combat()
        second=combat(energy=0)
        second['signature']=second['signature'].replace('hand:0:B|','').replace('A:32','A:26')
        final=dict(second,signature=second['signature'].replace('A:26','A:14'))
        for i,(before,after) in enumerate([(dict(first,map=True),first),(first,second),
                                           (second,final),(final,combat(hp=23,turn=3))]):
            trace.append(self.a,dict(env=before),dict(env=after))
            trace.context=([],[])
            trace.executed([i])
        return trace

    def test_suffix_excludes_current_action_and_incomplete_turns(self):
        from sts2_state_credit import labels
        trace=self.main_trace()
        tag=labels(trace)[1]
        self.assertEqual((tag['damage'],tag['spent'],tag['hand_delta']),(6,1,-1))
        self.assertEqual((tag['later_damage'],tag['turn_loss'],tag['left']),(12,10,0))
        trace.records.pop()
        self.assertNotIn('later_damage',labels(trace)[1])

    def test_transient_hand_changes_do_not_become_examples(self):
        from sts2_state_credit import clean_tags
        a=dict(key='full',after='partial',turn=3,damage=0,block=0,spent=0)
        b=dict(a,key='partial',after='full')
        c=dict(a,after='played',spent=1)
        self.assertEqual(clean_tags([a,b,a,b,c]),[None]*4+[c])
        self.assertEqual(clean_tags([a,None,b,c]),[a,None,b,c])
        self.assertEqual(clean_tags([a,dict(b,spent=1)])[0],a)

    def test_main_cache_bounded_deduplicated_and_prospective(self):
        from sts2_state_credit import labels
        from sts2_main_effects import archive,cached,SLOTS
        from sts2_visual_effects import training_rows
        trace=self.main_trace()
        with TemporaryDirectory(dir='.') as tmp,patch('sts2_main_effects.ROOT',Path(tmp)):
            for i,s in [(1,'expired'),(1+SLOTS,'old'),(2,'held'),(3,'old'),(4,'new')]:
                archive(trace,labels(trace),s,i,5 if s=='new' else 4)
            data=cached()
            self.assertEqual(len(data),4)
            pool=training_rows({},'held',5,data)
            self.assertEqual([r['seed'] for r in pool],['old','old'])
            self.assertEqual(len(training_rows({4:data[3]},'held',5,data)),2)

    def test_main_fork_preserves_progress_and_replays_map_once(self):
        from sts2_main_effects import review
        from sts2_risk_probe import state_key
        trace=self.main_trace()
        state=dict(before={'map':1},nodes=12,groups=3)
        result=dict(entry=dict(room='CombatRoom'),reason='map_return',trigger=None,loss=4)
        info=dict(frame=3,state=state_key(trace.records[2][1]))
        with patch('sts2_main_effects.archive',return_value=2),patch(
                'sts2_visual_effects.propose',return_value=([],info)) as propose_main:
            review(state,trace,self.head,'seed',[[0]],result,True)
            task=state.pop('verify')
            self.assertEqual(task['prefix']+task['paired_prefix']['actions'],[[0],[1]])
            self.assertTrue(task['fast_drag'])
            self.assertEqual(task['before'],{'map':1})
            review(state,trace,self.head,'seed',[[0]],result,True)
            review(state,trace,self.head,'other',[[0]],dict(result,trigger='hp_drop'),True)
            self.assertEqual(propose_main.call_count,1)
            self.assertNotIn('verify',state)
