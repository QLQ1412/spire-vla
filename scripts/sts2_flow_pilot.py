"""Serve a single isolated in-game evaluation batch. No desktop automation."""
import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path
from sts2_paths import GAME_DIR
import time

from PIL import Image
from sts2_mouse_infer import decode,predictor
from sts2_flow_eval import DATA,OUT,split,seeds,atomic
from sts2_ready import wait_needed

ROOT = DATA/'flow-pilot'
SEEDS = ['4N7M3T8L2C6','9RW2TK46F8A','65FBALR39W2']


def isolation():
    previous = seeds(split('train')) | seeds(split('val')) | set(
        json.loads((OUT/'holdout-plan.json').read_bytes())['seeds'])
    if previous.intersection(SEEDS):
        raise ValueError('Pilot seed overlap')
    for path in ('teacher.arm','teacher.active','whole.arm','mouse-jobs/arm'):
        if (DATA/path).exists():
            raise ValueError('Another game job is active')
    if (ROOT/'arm').exists() or (ROOT/'stop').exists():
        raise ValueError('Pilot arm or stop flag already present')


def duplicate_frame(path,previous):
    return (previous is not None and path.stat().st_size==previous.stat().st_size
            and path.read_bytes()==previous.read_bytes())


def screen_protected_edges(answer, retries):
    """Mirror the plugin's top bar interlock. Never substitute another action."""
    if answer.get('wait') or answer.get('rejected'):
        return retries
    path=answer['action']
    if answer.get('retrieval',{}).get('assistance')=='potion':
        edges=[b for a,b in zip(path,path[1:]) if (a[2]>=.5)!=(b[2]>=.5)]
        if len(edges)==2 and any(all(abs(b[0]*1920-x)<19 and abs(b[1]*1080-39)<19 for b in edges) for x in (533,595)):
            return 0
    if not any((a[2]>=.5)!=(b[2]>=.5) and b[1]<.12 for a,b in zip(path,path[1:])):
        return 0
    answer.update(events=[],protected_bar=True)
    if retries>=3:
        answer['rejected']='protected top bar'
    else:
        answer.update(wait=True,redraw=True)
    return retries+1


def serve(model,extended=False,local_test=False,weights=None):
    ROOT.mkdir(parents=True,exist_ok=True)
    isolation()
    if model in ('shared','context','supervised','auxiliary','night','night_fit','night_memory','night_blend','night_items','night_pure','night_aligned','night_reward','night_loop'):
        from sts2_unified_cache import read
        for name in ('train','val','test'):
            if seeds(read(name)).intersection(SEEDS):
                raise ValueError('Pilot seed overlaps unified dataset')
    if model in ('night','night_fit','night_memory','night_blend','night_items','night_pure','night_aligned','night_reward','night_loop'):
        from sts2_night import predictor as make_policy
        if model!='night' and model!='night_loop' and SEEDS!=['2A2799E7DB2']:raise ValueError('Training seed only')
        if model in ('night_pure','night_aligned','night_reward','night_loop'):
            from sts2_night import pure
            if model=='night_loop' and (weights is None or not weights.is_file()):
                raise ValueError('night_loop requires a checkpoint')
            if model=='night_loop' and weights.name.endswith('.policy.json'):
                from sts2_lab_switch import predictor as conditional_predictor
                predict=conditional_predictor(weights)
            elif model=='night_loop' and weights.name.endswith('.hybrid.pt'):
                from sts2_hybrid import predictor as hybrid_predictor
                predict=hybrid_predictor(weights)
            elif model=='night_loop' and weights.name.endswith('.student.pt'):
                from sts2_lab_runtime import predictor as student_predictor
                predict=student_predictor(weights)
            else:
                predict=pure(aligned=model=='night_aligned',reward=model=='night_reward',checkpoint=weights)
        else:
            predict=make_policy(model in ('night_fit','night_blend','night_items'),model in ('night_memory','night_blend','night_items'),model in ('night_blend','night_items'),model=='night_items')
    else:
        predict = predictor('focus' if model=='tempo' else model,42)
    guard_drags=model in ('tempo','camp','trail','rescue','draw')
    if guard_drags:
        from sts2_turn_bank import not_ready,bank
        bank()
    # Finish the first GPU request before arming the game.
    predict(DATA/split('val')[0]['image'])
    if hasattr(predict,'reset'):predict.reset()
    isolation()
    existing = set(ROOT.glob('batch-*'))
    deadline = time.monotonic()+600
    atomic(ROOT/'arm',('#extended\n' if extended else '')+'\n'.join(SEEDS)+'\n')
    print('ready',model,flush=True)
    try:
        proc=None
        if local_test:
            game=GAME_DIR
            startup=subprocess.STARTUPINFO()
            startup.dwFlags|=subprocess.STARTF_USESHOWWINDOW
            startup.wShowWindow=subprocess.SW_HIDE
            proc=subprocess.Popen([str(game/'SlayTheSpire2.exe')],cwd=game,startupinfo=startup,
                                  env=dict(os.environ,SteamAppId='2868840',STS2_LOCAL_PILOT='1',STS2_POTION_SLOTS='1' if model=='night_items' else '0',STS2_FILM='1' if model.startswith('night') else '0'),
                                  stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            print('isolated game pid',proc.pid,flush=True)
        else:
            os.startfile('steam://rungameid/2868840')
        while not (new:=set(ROOT.glob('batch-*'))-existing):
            if proc and proc.poll() is not None:raise RuntimeError('Game closed before startup')
            if time.monotonic()>deadline or (ROOT/'stop').exists():
                raise TimeoutError('Game did not claim the pilot batch')
            time.sleep(.5)
        folder, = new
        atomic(folder/'settings.json',json.dumps(dict(model=model,seed=42,extended=extended,seeds=SEEDS,training_seed=model in ('night_fit','night_memory','night_blend','night_items','night_pure','night_aligned','night_reward','night_loop'),
                                                     weights=getattr(predict,'weights',None),local_pid=proc.pid if proc else None,
                                                     run_token=os.environ.get('STS2_SELFPLAY_TOKEN'),
                                                     plugin=(OUT/'last-pilot-deployment.sha256').read_text().strip())))
        deadline = time.monotonic()+(140 if extended else 22)*60
        seen=set()
        previous={}
        drag_waits={}
        bar_retries={}
        while time.monotonic()<deadline:
            if (folder/'done').exists() or (ROOT/'stop').exists():
                if proc and (folder/'done').exists():proc.wait(timeout=40)
                return
            if proc and proc.poll() is not None:raise RuntimeError('Game closed during evaluation')
            if (folder/'error.log').exists():
                raise RuntimeError((folder/'error.log').read_text())
            for seed in SEEDS:
                d = folder/seed
                if not d.is_dir() or (d/'ended').exists():
                    continue
                for ready in sorted(set(d.glob('*.ready'))-seen):
                    if seed not in previous and hasattr(predict,'reset'):predict.reset()
                    seen.add(ready)
                    result = ready.with_suffix('.json')
                    if result.exists():
                        continue
                    path = ready.with_suffix('.png')
                    start = time.monotonic()
                    if shutil.disk_usage(ROOT).free<5_000_000_000:
                        answer=dict(rejected='low disk space',events=[])
                    elif duplicate_frame(path,previous.get(seed)) and (not model.startswith('night') or model in ('night_pure','night_aligned','night_reward','night_loop')):
                        answer=dict(wait=True,redraw=True,events=[])
                    else:
                        with Image.open(path) as im:
                            rect = (0,0,*im.size)
                        # Only path pixels are consumed by the policy.
                        answer = decode(predict(path),rect)
                        if getattr(predict,'retrieval',None):answer['retrieval']=predict.retrieval
                        if getattr(predict,'camp_hp',None):answer['visual_hp']=predict.camp_hp
                        if (guard_drags or model in ('stable','focus')) and wait_needed(path,answer):
                            answer['wait']=True
                            answer['events']=[]
                        elif guard_drags and drag_waits.get(seed,0)<2 and not_ready(path,answer):
                            drag_waits[seed]=drag_waits.get(seed,0)+1
                            answer.update(wait=True,animation=True,events=[])
                        else:
                            drag_waits[seed]=0
                    if model.startswith('night') and 'rejected' in answer and answer['rejected']!='low disk space':
                        answer.update(wait=True,redraw=True,invalid_prediction=answer.pop('rejected'),events=[])
                    bar_retries[seed]=screen_protected_edges(answer,bar_retries.get(seed,0))
                    previous[seed]=path
                    answer['latency_ms'] = round(1000*(time.monotonic()-start),2)
                    atomic(result,json.dumps(answer,allow_nan=False))
                    print(seed,path.stem,answer.get('rejected','wait' if answer.get('wait') else 'ok'),answer['latency_ms'],flush=True)
            # Short polling only for the latency-optimized conditional policy.
            time.sleep(.015 if getattr(predict,'low_latency',False) else .09)
        raise TimeoutError('Pilot exceeded runtime budget')
    finally:
        if (ROOT/'arm').exists():
            (ROOT/'arm').rename(ROOT/f'cancelled-{time.time_ns()}.txt')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=['qwen','spatial','prior','grounded','ui','stable','focus','tempo','camp','trail','rescue','draw','shared','context','supervised','auxiliary','night','night_fit','night_memory','night_blend','night_items','night_pure','night_aligned','night_reward','night_loop'],required=True)
    p.add_argument('--weights',type=Path)
    p.add_argument('--extended',action='store_true')
    p.add_argument('--local-test',action='store_true')
    p.add_argument('--seeds',nargs='+')
    args=p.parse_args()
    if args.seeds:
        if not 1<=len(args.seeds)<=3 or len(set(args.seeds))!=len(args.seeds) or any(
                not (4<=len(s)<=20 and s.isascii() and s.isalnum() and s==s.upper()) for s in args.seeds):
            p.error('Expected 1 to 3 unique uppercase alphanumeric seeds')
        SEEDS=args.seeds
    serve(args.model,args.extended,args.local_test,args.weights)
