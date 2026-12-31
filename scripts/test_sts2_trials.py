"""Checks for off-policy evaluation, observer timing and model selection."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path
import torch
from sts2_threat_trial import ordered_loss
from sts2_risk_select import select,metrics
from sts2_protocol_audit import measure,summary
from sts2_online_policy import Delta,distribution,update

class Trials(unittest.TestCase):
    def test_dashboard_escapes_errors_and_keeps_counters_separate(self):
        from sts2_dashboard import render
        status=dict(time=1,phase='error',error='<bad>',seed='TEST',nodes=12,completed=0,updates=4,groups=5,
                    trials=[dict(reason='death',hp_in=5,hp_out=0)])
        page=render(status,{},dict(exploration_act1_completions=2),
                    dict(trials=[dict(result=dict(reason='act1_complete'))]))
        self.assertNotIn('<bad>',page)
        self.assertIn('&lt;bad&gt;',page)
        self.assertIn('训练器记账通关 0 次',page)
        self.assertIn('探索分支已通关 2 次',page)
        self.assertIn('独立通关复测</small><strong>1',page)
        status.update(frame_channel=dict(checked=4,shared=83,mismatch=0),
                      inference_ms=dict(qwen=dict(n=30,p50=81.,p90=95.)),
                      deployment=dict(switches=0,frames=23,nodes=2))
        page=render(status,{},dict(state_credit=dict(states=5,pairs=6,changed_drags=1)),{})
        self.assertIn('主线实际换牌<b>0 次',page)
        self.assertIn('更改 1 次拖拽',page)
        self.assertIn('81.0 ms',page)
        self.assertIn('共享 83 帧',page)

    def test_censored_attack(self):
        def err(pred,loss):
            def logits(k):
                z=torch.full((1,25),-100.)
                z[0,k]=0
                return z
            valid=torch.tensor([True])
            return float(ordered_loss((logits(pred),logits(4),logits(2)[:,None]),
                torch.tensor([[6,4,2,loss,1]]),valid,valid))
        self.assertEqual(err(0,0),err(6,0))
        self.assertGreater(err(7,0),err(6,0))
        self.assertEqual(err(9,3),0)
        self.assertGreater(err(5,3),err(8,3))

    def test_selection_invariant_to_test_error(self):
        rows={}
        for family in range(4):
            for seed in range(3):
                scores=dict(mae=2.,auc=.75,bce=.5)
                rows[f'family{family}-{seed}']=dict(cost=family,val=scores,test=dict(scores),online=scores)
        original=select(rows)[0]
        self.assertEqual(original,['family0-0','family0-1','family0-2'])
        for name in original:rows[name]['test']['mae']=1000
        self.assertEqual(original,select(rows)[0])
        rows.pop(original[0])
        with self.assertRaises(ValueError):select(rows)
        self.assertEqual(metrics(torch.tensor([[.8,4.],[.1,0.]]),torch.tensor([4,0]))['mae'],0.)

    def test_protocol_clock(self):
        files={}
        with patch('sts2_protocol_audit.read',side_effect=lambda p:files[p.name]),patch.object(Path,'stat',return_value=SimpleNamespace(st_mtime_ns=123)):
            d=Path('example')
            def send(name,data):files[name]=data
            prev=dict(seq=3,signature='state|NEndTurnButton:EndTurnButton',floor=2,readyForCommand=True)
            send('0000003.env',prev)
            send('0000004.cmd',dict(kind='act',after=3,action=[[.89,.82,1,0],[.89,.82,0,.03]]))
            send('0000004.ready','ok')
            send('0000004.env',dict(prev,seq=4,settleMs=100,polls=3,boosted=True,complete=False,dead=False))
            result=measure(d,4)
            self.assertEqual(result['kind'],'boost_turn')
            self.assertTrue(result['valid_sequence'])
            stats=summary([result,dict(result,frame_rejected=True,ms=100000)])
            self.assertEqual(stats['boost_turn']['median_ms'],result['ms'])
            self.assertEqual(stats['boost_turn']['rejected'],1)

    def test_default_grpo_still_two_steps(self):
        torch.manual_seed(578)
        import copy
        model=Delta()
        same=copy.deepcopy(model)
        x=torch.randn(1,160)
        f=torch.randn(1,5,100)
        p=torch.zeros(1,5)
        old=distribution(model,x,f,p).detach()
        branches=[[(x,f,p,old,torch.tensor([i]))] for i in (0,1)]
        update(model,branches,[1,2])
        update(same,branches,[1,2],steps=2)
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(model.parameters(),same.parameters())))
        with self.assertRaises(ValueError):update(same,branches,[1,2],steps=0)

if __name__=='__main__':unittest.main()
