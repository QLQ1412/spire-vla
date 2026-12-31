import unittest,torch
from sts2_recovery_net import SpatialPrototype
from sts2_turn_watch import transition
from sts2_threat import Threat

class TestScreen(unittest.TestCase):
    def test_illumination(self):
        torch.manual_seed(73)
        frame=torch.zeros(1,72,128,3)
        frame[:,23:40,63:86]=torch.rand(1,17,23,3)*150
        xy=torch.tensor([[74.5/128,31.5/72]])
        net=SpatialPrototype().eval()
        net.learn(frame,xy)
        with torch.no_grad():
            for gain in [.33,.7,1.,1.5]:
                _,prediction,logits,_=net.locate(frame*gain+4)
                self.assertTrue(torch.allclose(xy,prediction,atol=.01))
                self.assertGreater(float(logits.max()),5.)
    def test_censoring(self):
        r=dict(turn=1,hp=41,floor=2,enemies={'enemy':10},shield=0,energy=1)
        a=dict(r,shield=5,energy=0)
        b=dict(a,turn=2,hp=39)
        xy=[.4,.9,.5,.4]
        end=[.9,.8,.9,.8]
        sample=transition(r,a,b,xy,end)
        self.assertEqual(sample['loss'],2)
        self.assertIsNone(transition(r,r,b,xy,end))
        self.assertIsNone(transition(r,a,dict(b,floor=3),xy,end))
        self.assertIsNone(transition(r,a,dict(b,turn=3),xy,end))
        self.assertIsNone(transition(r,a,None,xy,end))
    def test_shield_distribution(self):
        net=Threat().eval()
        def point(i):
            z=torch.full((1,25),-torch.inf)
            z[:,i]=0.
            return z
        risk,hp=net.estimate((point(11),point(5),torch.stack([point(0),point(5),point(8)],1)))
        self.assertTrue(torch.equal(hp,torch.tensor([[6.,1.,0.]])))
        self.assertTrue(torch.equal(risk,torch.tensor([[1.,1.,0.]])))

if __name__=='__main__':unittest.main()
