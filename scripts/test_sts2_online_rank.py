import unittest,torch,copy
from unittest.mock import patch
from sts2_online_policy import Delta,update,distribution
from sts2_online_rank import pack,unpack,comparison,fork_data,verify_needed,verdict
from sts2_bbm import Advisor,Episodes
import sts2_online_grpo as g

class TestRank(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(91)
        self.head=Delta()
        h=torch.randn(1,160)
        f=torch.randn(1,5,100)
        f[0,:,-4:]=2*torch.tensor([[.3,.85,.48,.45],[.54,.86,.72,.40],
            [.2,.35,.2,.35],[.6,.3,.6,.3],[.7,.35,.7,.35]])-1
        p=torch.tensor([[0.,-.01,-2.,-2.,-1e4]])
        old=distribution(self.head,h,f,p).detach()
        self.rows=[(h,f,p,old,torch.tensor([j])) for j in range(3)]
        self.result=dict(hp_in=9,loss=9,returned=False,reason='death',trigger='death',
            entry=dict(room='CombatRoom',coord='4,12'),floor=13,reward=-109.)
    def test_rank_replay(self):
        a,b,c=self.rows
        groups=unpack(pack([[a,a],[a,b]]))
        pairs=fork_data(groups,[-109,98])
        self.assertEqual(pairs,[(1,1,0,1.)])
        self.assertFalse(fork_data([[c,a],[b,b]],[-109,98]))
        self.assertFalse(fork_data(groups,[98,98]))
        self.assertEqual(comparison(self.head,[a,b])['changes'],0)
        info=update(self.head,groups,[-109,98],pairs=pairs)
        self.assertGreater(info['gain'],0)
        self.assertGreater(info['preference_gain'],0)
        self.assertLess(info['kl'],.02)
        self.assertTrue(verify_needed(self.result,comparison(self.head,[a,b])))
        self.assertFalse(verify_needed(self.result,dict(drags=0)))
    def test_verdict(self):
        a=self.result
        b=dict(a,returned=True,loss=1)
        self.assertEqual(verdict(a,b),'better')
        self.assertEqual(verdict(b,a),'worse')
        self.assertEqual(verdict(a,a),'both_failed')
        self.assertEqual(verdict(a,dict(b,hp_in=50)),'incomparable')
    @patch.object(g,'cache_group')
    def test_resume(self,cache):
        class Player:fast=0
        class Env:
            token='mock'
            pid=3
            def restore(self,s):return s
        m=Player()
        m.head=self.head
        m.advisor=Advisor(Episodes())
        a,b,c=self.rows
        r=self.result
        s=dict(run=1,nodes=26,updates=2,groups=4,completed=0,deaths=2,failures=2,
               before={'map':True},history=[],pending=dict(result=r,after=None,prefix=[1],
               greedy=pack([[a]]),branches=pack([[a],[a],[a]]),trials=[r]*3,rng=torch.get_rng_state()))
        def rollout(game,model,obs,show,explore=False,**kw):
            show({'floor':13,'hp':9},1)
            return {},dict(r,reason='map_return',returned=True,reward=98.,loss=1),[b],[]
        class Stop(Exception):pass
        def check():
            if s['groups']==5 and not s.get('verify'):raise Stop
        with patch.object(g,'check',check),patch.object(g,'save'),patch.object(g,'write'),patch('builtins.print'),patch.object(g,'episode',side_effect=rollout) as play,self.assertRaises(Stop):
            g.train(Env(),m,s)
        self.assertEqual([v.kwargs.get('explore',False) for v in play.call_args_list],[True,False])
        cache.assert_called_once()
        self.assertEqual(s['last_verify']['verdict'],'better')
        self.assertEqual(s['updates'],3)
        self.assertEqual(s['run'],2)
        self.assertIsNone(s['before'])
    def test_win_without_real_change(self):
        class Player:fast=0
        class Env:
            token='mock'
            pid=3
            def restore(self,s):return s
        m=Player()
        m.head=self.head
        r=self.result
        trial=copy.deepcopy(self.head)
        with torch.no_grad():trial.out.weight.fill_(1.e-7)
        task=dict(result=r,before={},prefix=[1],seed='x',variant='grpo_rank',candidate=trial.state_dict())
        s=dict(run=2,nodes=26,updates=3,groups=5,completed=0,deaths=2,failures=2,
               before=None,history=[],pending=None,verify=task)
        class Stop(Exception):pass
        def check():
            if not s.get('verify'):raise Stop
        replay=({},dict(r,reason='map_return',returned=True,reward=98.,loss=1),[self.rows[0]],[])
        with patch.object(g,'check',check),patch.object(g,'save'),patch.object(g,'write'),patch('builtins.print'),patch.object(g,'episode',return_value=replay),self.assertRaises(Stop):
            g.train(Env(),m,s)
        self.assertEqual(s['last_verify']['verdict'],'better')
        self.assertFalse(s['last_verify']['adopted'])
        self.assertEqual(s['last_verify']['control']['changes'],0)
        self.assertFalse(m.head.out.weight.any())

    def test_larger_jump_requires_replicated_win(self):
        from types import SimpleNamespace
        from sts2_visual_margin import MemoryRank
        from sts2_risk_probe import state_key,visual_pair
        from test_sts2_risk_probe import combat
        a,b=self.rows[:2]
        r=self.result
        better=dict(r,returned=True,reason='map_return',loss=1,reward=98.)
        for last in (r,better):
            model=SimpleNamespace(head=self.head,fast=0,rank_memory=MemoryRank())
            game=SimpleNamespace(token='mock',pid=0,restore=lambda snap:snap)
            task=dict(before={},prefix=[1],result=r,seed='trial',variant='local_rank',baseline=r,
                      patch=visual_pair(a[0],a[1],0,1,.01),paired_prefix=dict(actions=[]),
                      proposal=dict(source='risk_probe',matcher='local_return',state=state_key(combat())))
            s=dict(run=0,nodes=1,updates=1,groups=1,completed=0,deaths=1,failures=1,
                   before=None,pending=None,history=[],verify=task)
            outcomes=iter([better,r,last])
            def play(*args,**kwargs):
                change=task['variant']=='local_rank'
                if change:model.rank_memory.switches=[dict(key=0,step=1,new=1,boost=.2)]
                row=b if change else a
                kwargs['trace'].records=[(row,combat(),combat(energy=0),None)]
                return {},next(outcomes),[row],[]
            def check():
                if not s.get('verify'):raise InterruptedError
            with patch.object(g,'check',check),patch.object(g,'save'),patch.object(g,'write'),patch('builtins.print'),patch.object(g,'episode',side_effect=play) as runner,self.assertRaises(InterruptedError):
                g.train(game,model,s)
            self.assertEqual(runner.call_count,3)
            self.assertEqual('accepted_visual' in s,last is better)
            self.assertEqual(s['last_verify']['adopted'],last is better)
if __name__=='__main__':unittest.main()
