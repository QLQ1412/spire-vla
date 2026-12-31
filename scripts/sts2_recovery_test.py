"""Offline boundary and provenance checks using only temporary records."""
import json,os,tempfile,unittest
from pathlib import Path
from sts2_samples import require_mouse,boundaries

class RecoveryTest(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]/'tmp')
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.a=self.root/'1.ack'
        self.b=self.root/'3.ack'
        for name,t in [('1.decision',1),('1.state',2),('1.cmd',2),('1.after',3),
                       ('1.ack',3),('3.decision',6),('3.state',7),('3.ack',8),('3.after',8)]:
            self.put(name,t,'1 map:0,0')
    def put(self,name,t,content=''):
        p=self.root/name
        p.write_text(content)
        os.utime(p,(1700000000+t,)*2)
    def test_recovered_result(self):
        self.put('2.recovering',4)
        self.put('2.recovery',5)
        with self.assertRaisesRegex(ValueError,'recovery transition'):
            require_mouse(self.a,self.b,boundaries(self.root))
        require_mouse(self.b,None,boundaries(self.root))
        require_mouse(self.a,None,boundaries(self.root))
    def test_pending(self):
        self.put('2.recovering',4)
        with self.assertRaises(ValueError):require_mouse(self.b,None,boundaries(self.root))
    def test_stale_decision(self):
        self.put('2.recovering',4)
        self.put('2.recovery',5)
        self.put('3.decision',3)
        with self.assertRaises(ValueError):require_mouse(self.b,None,boundaries(self.root))
    def test_source(self):
        self.put('protocol',1,'mouse-v2')
        with self.assertRaisesRegex(ValueError,'missing execution record'):
            require_mouse(self.a,self.b,[])
        for source in ('retry','navigation','control_recovery','rest_recovery','teacher_mouse'):
            self.put('1.execution',1,json.dumps(dict(source=source,decision='1',command='map:0,0')))
            if source=='teacher_mouse':require_mouse(self.a,self.b,[])
            else:
                with self.assertRaises(ValueError):require_mouse(self.a,self.b,[])
        self.put('1.internal',1)
        with self.assertRaises(ValueError):require_mouse(self.a,self.b,[])

if __name__=='__main__':unittest.main()
