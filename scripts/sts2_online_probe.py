"""Read-only probes against archived nodes. Never write to main-run progression."""
from pathlib import Path
import shutil,json,time
import torch
from PIL import Image
from sts2_online_env import OUT,DATA,write,read
from sts2_rest_data import region,small
from sts2_hybrid import shrink

CASES=[('639338840985223134','AAEE3592132','0-8-4-7',135),
       ('639334500162238477','AAEE3592132','0-8-1-7',237),
       ('639338828332358503','D13B67C1AF1','0-7-3-6',77)]

@torch.inference_mode()
def measure(net,path):
    with Image.open(path) as im:
        x=shrink(torch.from_numpy(small(im))[None].cuda())
        hud=torch.from_numpy(region(im))[None].cuda()
    conf,point,s,gate=net.locate(x)
    return dict(scene=float(gate),peak=float(s.max()),xy=point[0].tolist(),value=float(net.value(hud).sigmoid()))

def keep_frame(path,name,net,extra):
    directory=OUT/'camp'
    directory.mkdir(exist_ok=True)
    shutil.copyfile(path,directory/(name+'.png'))
    report=dict(**extra,**measure(net,path))
    write(directory/(name+'.json'),report)
    return report

def run_cases(game,model):
    trigger=OUT/'probe-request.json'
    if not trigger.exists() or not model.recovery:return
    request=read(trigger)
    if request.get('name')!='camp':return
    directory=OUT/'camp'
    directory.mkdir(exist_ok=True)
    log=directory/'probe.json'
    records=[]
    for i,(batch,seed,node,step) in enumerate(CASES):
        folder=DATA/'flow-pilot'/('batch-'+batch)/seed
        snapshot=read(folder/'nodes'/(node+'.save'))
        coord=snapshot['visited_map_coords'].pop()
        floor=len(snapshot['visited_map_coords'])+1
        expected=snapshot['players'][0]['current_hp']
        prefix=read(folder/f'{step:04}.json')['action']
        if seed!=snapshot['rng']['seed']:raise ValueError('Archived seed changed')
        write(OUT/'live.json',dict(phase='camp_probe',seed=seed,pid=game.pid,session=game.token,
                                   floor=floor,hp=expected,time=time.time(),case=i+1))
        game.restore(snapshot)
        obs=game.command('act',action=prefix)
        env=obs['env']
        if env['room']!='RestSiteRoom' or env['floor']!=floor or env['map'] or env['hp']!=expected:
            records.append(dict(seed=seed,hp=expected,skipped='archived entry mismatch'))
            write(log,records)
            continue
        tag='case-'+str(i)
        before=keep_frame(obs['png'],tag,model.recovery,dict(seed=seed,floor=floor,hp=expected))
        model.reset()
        raw,_=model.act(obs['png'])
        if raw is not None:
            follow=game.command('act',action=raw)
            result=follow['env']
            before.update(hp_after=result['hp'],action=raw[-1][:2],gain=result['hp']-env['hp'])
            for j in range(7):
                if follow['env']['map'] or follow['env']['dead']:break
                next_action,_=model.act(follow['png'])
                if next_action is None:break
                follow=game.command('act',action=next_action)
            before.update(returned=follow['env']['map'],final_hp=follow['env']['hp'])
        print('camp probe',before,flush=True)
        records.append(before)
        write(log,records)
    trigger.replace(directory/'probe-done.json')
