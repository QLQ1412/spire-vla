import unittest,io
import torch
from sts2_bbm import Advisor,Planner,Episodes
from sts2_online_policy import Delta,distribution,update

class TestMemory(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.h=torch.randn(1,160)
        self.f=torch.randn(1,5,100)
        self.f[0,:,-4:]=2*torch.tensor([[.3,.85,.48,.45],[.54,.86,.72,.40],
            [.2,.35,.2,.35],[.6,.3,.6,.3],[.7,.35,.7,.35]])-1
        self.p=torch.tensor([[-.1,0.,-1.,-2.,-1e4]])
        self.m=Episodes()
    def row(self,i):
        return (self.h,self.f,self.p,None,torch.tensor([i]))
    def test_first_fork_only(self):
        a,b,c=map(self.row,range(3))
        self.assertEqual(self.m.learn([[a],[b]],[1,1]),0)
        self.assertEqual(self.m.learn([[a,c,a],[a,b,b]],[1,3]),0)
        self.assertEqual(self.m.learn([[a,a,b],[a,b,a]],[10,0]),1)
        advise=Advisor(self.m)
        d=torch.zeros_like(self.p)
        self.assertIs(advise(None,self.h,self.f,self.p,d),self.p)
        self.assertEqual(advise.counts['changes'],1)
        shift=self.m.query(self.h,self.f,self.p)
        self.assertGreater(shift[0,0],0)
        self.assertLess(shift[0,1],0)
        self.assertFalse(shift[0,2:].any())
        self.assertFalse(self.m.query(-self.h,self.f,self.p).any())
        p=self.p.clone()
        p[0,0]=-1e4
        self.assertFalse(self.m.query(self.h,self.f,p).any())
        self.m.learn([[b],[a]],[10,0])
        self.assertTrue(torch.allclose(self.m.query(self.h,self.f,self.p),d))
    def test_bound_resume_replay(self):
        self.m.capacity=2
        for _ in range(5):self.m.learn([[self.row(0)],[self.row(1)]],[10,0])
        stream=io.BytesIO()
        torch.save(self.m.store,stream)
        stream.seek(0)
        m=Episodes(torch.load(stream,weights_only=True))
        self.assertEqual(len(m),2)
        head=Delta()
        adv=Advisor(m,shadow=False)
        p=adv(None,self.h,self.f,self.p,head(self.h,self.f).detach())
        self.assertEqual(int(p.argmax()),0)
        old=distribution(head,self.h,self.f,p).detach()
        groups=[[(self.h,self.f,p,old,torch.tensor([i]))] for i in [0,1]]
        self.assertGreater(update(head,groups,[2,0])['gain'],0)
    def test_carry_expires(self):
        planner=Planner.__new__(Planner)
        calls=[]
        def vote(path):
            calls.append(path)
            return torch.tensor([.1,.8,.1])
        planner.ask=vote
        planner.reset()
        def step(h):return planner('image',h,self.f,self.p,self.p)
        first=step(self.h)
        self.assertTrue(first.any())
        self.assertTrue(torch.allclose(step(self.h),first*.7))
        step(self.h)
        self.assertEqual(len(calls),1)
        step(self.h)
        step(-self.h)
        self.assertEqual(len(calls),3)
        planner.reset()
        self.assertIsNone(planner.anchor)
    def test_visual_carry_and_scene_change(self):
        planner=Planner.__new__(Planner)
        planner.reset()
        calls=[]
        def ask(path):
            calls.append(path)
            return torch.tensor([.9,.1,0.])
        planner.ask=ask
        scene=torch.zeros(3,6,24)
        def step(p,frame):return planner('rgb',self.h,self.f,p,p,frame)
        first=step(self.p,scene)
        click=self.p.clone()
        click[0,2]=1.
        self.assertFalse(step(click,scene).any())
        self.assertTrue(torch.allclose(step(self.p,scene),first*.85**2))
        self.assertEqual(len(calls),1)
        step(self.p,scene+20)
        self.assertEqual(len(calls),2)
        step(click,scene+20)
        step(click,scene+20)
        self.assertIsNone(planner.anchor)

    def test_mask_never_redirects_click(self):
        self.m.learn([[self.row(0)],[self.row(1)]],[10,0])
        adv=Advisor(self.m,shadow=False)
        p=self.p.clone()
        p[0,2]=.05
        self.assertTrue(torch.equal(adv(None,self.h,self.f,p,torch.zeros_like(p)),p))
        p[0,2]=-.02
        p[0,0]=-.5  # Without the guard, demoting card 1 would select the click.
        self.assertTrue(torch.equal(adv(None,self.h,self.f,p,torch.zeros_like(p)),p))

if __name__=='__main__':unittest.main()
