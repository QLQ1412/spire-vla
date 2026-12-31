"""Fast checks for the online trainer. No game launch or file writes."""
import unittest
import copy
from unittest.mock import patch
from pathlib import Path
import torch
from sts2_online_env import mapkey
from sts2_online_grpo import episode,outcome,reason,seed_for
from sts2_online_policy import Delta,distribution,update,remember
import sts2_online_grpo as online

def env(f,hp,screen='room',sig='same'):
    return dict(floor=f,map=screen=='map',hp=hp,maxhp=80,dead=hp<=0,complete=screen=='finished',
        signature=sig,room='CombatRoom',coord='3,0')
def observation(e):
    return dict(png=Path('image.png'),env=e,snap={'floor':e['floor']} if e['map'] else None)
class Game:
    def __init__(self,states):self.states=iter(states)
    def command(self,k,action):
        assert k=='act'
        return observation(next(self.states))
class Model:
    def reset(self):self.count=0
    def act(self,path,explore):
        assert isinstance(path,Path)
        self.count+=1
        return [self.count],self.count if explore else None

class TestOnline(unittest.TestCase):
    def test_stale_input_is_not_training_data(self):
        start=observation(env(1,55,'map'))
        c=dict(env(2,55),stale=True)
        game=Game([env(2,55),c,env(2,53,'map')])
        _,result,rows,prefix=episode(game,Model(),start,lambda *x:None,explore=True)
        self.assertEqual(result['refreshes'],1)
        self.assertEqual(result['steps'],2)
        self.assertEqual(rows,[1,1])
        self.assertEqual(prefix,[[1]])
    def test_receipts(self):
        from sts2_online_env import validate_receipt
        x=dict(seq=2,protocol=2,map=False,actIndex=0,dead=False,complete=False,readyForCommand=True)
        validate_receipt(x,2)
        validate_receipt(dict(x,complete=True,readyForCommand=False,actIndex=1),2)
        for bad in (dict(seq=0),dict(dead=True),dict(actIndex=1),dict(readyForCommand=False),
                    dict(actIndex=1,complete=True,map=True,readyForCommand=False)):
            with self.assertRaises(ValueError):validate_receipt(dict(x,**bad),2)

    def test_entropy_mask(self):
        from sts2_online_policy import entropy_weights
        owner=torch.tensor([0,0,0,1,1])
        lp=torch.tensor([[0.,0.],[8.,0.],[2.,0.],[1.,0.],[1.,0.]]).log_softmax(-1)
        self.assertTrue(torch.allclose(entropy_weights(lp,owner,.3),torch.tensor([.5,0.,0.,.25,.25])))
        self.assertTrue(torch.allclose(entropy_weights(lp,owner,1.),torch.tensor([1/6,1/6,1/6,.25,.25])))
        with self.assertRaises(ValueError):entropy_weights(lp,owner,0.)

    def test_boundaries(self):
        self.assertIsNone(reason(1,env(2,53,sig='reward:Gold'),33,0))
        self.assertIsNone(reason(1,env(1,53,'map'),1,0))
        self.assertEqual(reason(1,env(2,53,'map'),35,0),'map_return')
        self.assertEqual(reason(1,env(2,0),90,6),'death')
        self.assertEqual(reason(17,env(18,1,'finished'),50,0),'act1_complete')
        self.assertEqual(reason(16,dict(env(17,13,'finished'),actIndex=1),61,0),'act1_complete')
        self.assertEqual(reason(16,dict(env(17,0,'finished'),actIndex=1),61,0),'death')
        self.assertIsNone(reason(17,dict(env(18,13,'finished'),actIndex=0),61,0))
        self.assertIsNone(reason(1,env(2,53),2,0))
        with self.assertRaises(ValueError):reason(1,env(3,53),2,0)

    def test_hp(self):
        healed=outcome(env(1,80),env(2,80),'map_return',6,0,{'room':'CombatRoom'},74)
        self.assertEqual(healed['reward'],98.5)
        self.assertIsNone(healed['trigger'])
        for hp,trigger in [(65,None),(64,'hp_drop'),(35,'hp_drop')]:
            a=outcome(env(1,80),env(2,hp),'map_return',6,0,{})
            self.assertEqual(a['trigger'],trigger)
        self.assertEqual(outcome(env(1,80),env(2,79),'stuck',6,5,{})['trigger'],'stuck')

    def test_map_to_map(self):
        first=observation(env(0,80,'map'))
        frames=[env(1,80),env(1,78,sig='turn2'),env(1,64,sig='reward:Card'),env(1,64,'map')]
        model=Model()
        _,r,samples,prefix=episode(Game(frames),model,first,lambda *a:None)
        self.assertEqual((r['steps'],r['trigger'],len(prefix),len(samples)),(4,'hp_drop',1,0))
        _,r,samples,_=episode(Game(frames),model,first,lambda *a:None,explore=True,fixed=prefix,expected=r['entry'])
        self.assertEqual(len(samples),3)
        self.assertEqual(model.count,3)
        with self.assertRaises(ValueError):
            episode(Game(frames),model,first,lambda *a:None,explore=True,fixed=prefix,expected={'coord':'other'})

    def test_repeat(self):
        _,r,_,_=episode(Game([env(1,80)]*9),Model(),observation(env(0,80,'map')),lambda *a:None)
        self.assertEqual(r['reason'],'stuck')

    def test_boss_deaths_compare_progress_not_idle_steps(self):
        from sts2_risk_probe import near_miss
        def attempt(left):
            def frame(hp):return env(17,40,sig=f'enemy:1:WATERFALL_GIANT:{hp}')
            game=Game([frame(240),frame(left),env(17,0,sig='')])
            return episode(game,Model(),observation(env(16,68,'map')),lambda *args:None)[1]
        trials=[attempt(x) for x in (200,120,40,24)]
        self.assertTrue(near_miss(trials[0],trials))
        self.assertAlmostEqual(trials[-1]['progress']['fraction'],.9)
        self.assertEqual(online.group_scores(trials)[-1],-159.)
        self.assertFalse(near_miss(trials[0],trials[:3]+[attempt(241)]))
        self.assertEqual(online.group_scores(trials[:3]+[attempt(241)]),[-168.]*4)

    def test_defeat_signal(self):
        progress=online.single_enemy_progress
        e='enemy:1:TERROR_EEL:'
        row=lambda hp:dict(reason='death',reward=-121,progress=progress(['map',e+'100',e+str(hp),'']))
        self.assertEqual(online.group_scores([row(80),row(60)]),[-119,-117])
        self.assertEqual(online.group_scores([row(80),row(79)]),[-121,-121])
        self.assertEqual(online.group_scores([row(60),dict(reason='map_return',reward=99)]),[-121,99])
        for sig in (e+'999999999',e+'30|enemy:2:X:4','enemy:2:X:5'):
            self.assertIsNone(progress([e+'100',sig]))

    def test_conservative_damage_and_idle_only(self):
        a='enemy:1:A:'
        b='enemy:2:B:'
        start=a+'50|'+b+'50'
        item=online.combat_progress([start,b+'30|'+a+'30',a+'10',''])
        self.assertAlmostEqual(item['fraction'],.6)
        self.assertIsNone(online.combat_progress([start,b+'30',b+'40']))
        self.assertIsNone(online.combat_progress([start,'enemy:3:C:10']))
        self.assertIsNone(online.combat_progress([a+'90',a+'40',a+'50']))
        x=dict(reward=-120,reason='death',idle=0)
        y=dict(reward=-120.5,reason='death',idle=1)
        self.assertEqual(online.group_scores([x,y]),[-120,-120])
        x['progress']=item
        y['progress']=online.combat_progress([start])
        self.assertEqual(online.group_scores([x,y]),[-114,-120])

    def test_step_shrinking(self):
        torch.manual_seed(123)
        head=Delta()
        h=torch.randn(16,160)
        x=torch.randn(16,5,100)
        p=torch.zeros(16,5)
        original=distribution(head,h,x,p).detach()
        bank=remember(head,None,[(h,x,p,original,torch.zeros(16,dtype=torch.long))])
        scales=[]
        for _ in range(16):
            old=distribution(head,h,x,p).detach()
            groups=[list(zip(*(t.split(1) for t in (h,x,p,old,torch.full((16,),j))))) for j in (0,1)]
            r=update(head,groups,[0,1],bank)
            self.assertLessEqual(r['old_kl_after'],.01)
            self.assertLessEqual(r['old_kl_after']-r['old_kl_before'],.002001)
            scales.append(r['step_scale'])
        self.assertTrue(any(0<s<1 for s in scales))

    def test_rng(self):
        s=dict(players=[dict(deck=[1],current_hp=56)],rng=dict(seed='test',counter=2))
        d=copy.deepcopy(s)
        d['rng']['counter']=4
        self.assertNotEqual(mapkey(s),mapkey(d))
        self.assertNotEqual(seed_for(0),seed_for(3))

    def test_group(self):
        torch.manual_seed(18)
        model=Delta()
        h=torch.randn(1,160)
        x=torch.randn(1,5,100)
        p=torch.zeros(1,5)
        old=distribution(model,h,x,p).detach()
        groups=[[(h,x,p,old,torch.tensor([i]))]*(i+1) for i in range(4)]
        bank=None
        for _ in range(17):bank=remember(model,bank,groups[0]*16)
        self.assertEqual(len(bank[0]),256)
        self.assertIn('skipped',update(model,groups,[1,1,1,1]))
        result=update(model,groups,[2,1,-1,-2],bank)
        self.assertEqual(result['replay'],256)
        self.assertLessEqual(result['old_kl_after'],.002)
        self.assertGreater(result['gain'],0)
        self.assertLess(result['kl'],.02)
        with self.assertRaises(ValueError):update(model,groups,[2,1,-1,-2])

    def test_resume_original_or_new_run(self):
        # Simulate one triggered group and stop at the next main node, without a game.
        for failed in (True,False):
            s=dict(run=0,nodes=0,updates=0,groups=0,completed=0,deaths=0,failures=0,
                   before=None,pending=None,history=[],warmup=True)
            class Env:
                token='mock'
                pid=5
                def __init__(self):self.restarts=[];self.restored=[]
                def command(self,k,seed):
                    self.restarts.append(seed)
                    return dict(snap={'rng':{'seed':seed},'floor':0},env=env(0,80,'map'))
                def restore(self,snap):
                    self.restored.append(snap['floor'])
                    return dict(snap=snap,env=env(snap['floor'],80,'map'))
            class Player:
                fast=0
                head=None
            before=env(0,80,'map')
            finish=env(1,0) if failed else env(1,55,'map')
            r=outcome(before,finish,'death' if failed else 'map_return',6,0,{'coord':'3,0','room':'CombatRoom'})
            class Ready(Exception):pass
            def play(g,m,o,show,explore=False,**kwargs):
                if not explore and s['nodes']>0:raise Ready()
                after=observation(finish)
                if after['snap']:after['snap']['rng']=o['snap']['rng']
                return after,r,[1],['click']
            game=Env()
            with patch.object(online,'remember',return_value=None),patch.object(online,'write'),patch.object(online,'save'),patch.object(online,'check'), \
                 patch.object(online,'episode',play),patch.object(online,'update',return_value={'kl':.001}) as step, \
                 patch('builtins.print'),self.assertRaises(Ready):
                online.train(game,Player(),s)
            self.assertEqual(step.call_count,1)
            self.assertEqual((s['nodes'],s['groups'],s['updates']),(1,1,1))
            self.assertEqual(game.restored,[0]*4+([] if failed else [1]))
            self.assertEqual((len(game.restarts),s['deaths']),(2,1) if failed else (1,0))
if __name__=='__main__':unittest.main()
