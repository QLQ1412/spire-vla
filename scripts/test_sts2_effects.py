import unittest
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
