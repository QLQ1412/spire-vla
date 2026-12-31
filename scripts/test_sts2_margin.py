import unittest,torch
from sts2_online_policy import Delta,distribution
from sts2_visual_margin import fit_local,MemoryRank,propose_local
from sts2_online_env import paced

class Checks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(782)
        self.head=Delta()
        self.h=torch.randn(1,160)
        self.f=torch.randn(1,5,100)
        self.f[0,:,-4:]=2*torch.tensor([[.3,.85,.48,.45],[.54,.86,.72,.40],
            [.2,.35,.2,.35],[.6,.3,.6,.3],[.7,.35,.7,.35]])-1
        self.p=torch.tensor([[0.,-.75,-2.,-2.,-1e4]])
        lp=distribution(self.head,self.h,self.f,self.p).detach()
        self.rows=[(self.h,self.f,self.p,lp,torch.tensor([j])) for j in range(3)]
        self.r=dict(hp_in=9,loss=9,returned=False,reason='death',trigger='death',
            entry=dict(room='CombatRoom',coord='4,12'),floor=13,reward=-109.)
        self.better=dict(self.r,reason='map_return',returned=True,reward=94.)
    def test_only_matching_choices(self):
        a,b,c=self.rows
        pair,info=fit_local(self.head,[a],self.r,[[b]],[self.better])
        self.assertIsNone(fit_local(self.head,[a],self.r,[[b],[b]],[self.r,self.better]))
        self.assertIsNone(fit_local(self.head,[a],self.r,[[c]],[self.better]))
        mem=MemoryRank(pair)
        d=torch.zeros_like(self.p)
        self.assertEqual(mem(-self.h,self.f,self.p,d).argmax(),0)
        masked=self.p.clone()
        masked[0,1]=-1e4
        self.assertEqual(mem(self.h,self.f,masked,d).argmax(),0)
        self.assertEqual(mem(self.h,self.f,self.p,d).argmax(),1)
        self.assertEqual(mem(self.h,self.f,self.p,d).argmax(),0)
        mem.reset()
        self.assertEqual(mem(self.h,self.f,self.p,d).argmax(),1)
        self.assertEqual(mem.changed,1)
        for _ in range(60):mem=mem.merged(pair)
        self.assertEqual(len(mem.store[0]),48)
    def test_wider_margin_needs_matching_win_and_death(self):
        a,b,_=self.rows
        self.p[0,1]=-1.85
        self.assertIsNone(fit_local(self.head,[a],self.r,[[b]],[self.better]))
        patch=propose_local(self.head,[a],self.r,[[b]],[self.better])
        self.assertEqual(patch[1]['matched_winners'],1)
        self.assertIsNone(propose_local(self.head,[a],dict(self.r,reason='map_return'),[[b]],[self.better]))
        self.assertIsNone(propose_local(self.head,[a],self.r,[[b],[b]],[self.better,self.r]))
        self.p[0,1]=-2.7
        self.assertIsNone(propose_local(self.head,[a],self.r,[[b]],[self.better]))
    def test_pace(self):
        a=[[i/32,.55,int(1<=i<=30),.05] for i in range(32)]
        b=paced(a,.65)
        self.assertTrue(all(i[:3]==j[:3] for i,j in zip(a,b)))
        self.assertAlmostEqual(sum(x[3] for x in b[1:]),1.55*.65)
        self.assertEqual(paced(a,1.),a)
        with self.assertRaises(ValueError):paced(a,.2)

if __name__=='__main__':unittest.main()
