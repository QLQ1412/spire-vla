"""Measure complete screenshot predictors on previously unseen teacher decisions."""
import gc,json,time
import numpy as np
import torch
from sts2_fast_replay import rows,loadrow,evaluate,WORK,atomic
from sts2_mouse_infer import predictor,decode
from sts2_ready import wait_needed
from sts2_turn_bank import not_ready
from sts2_ground_cache import DATA

folders=['teacher-639333477541899352','teacher-639333490837732636','teacher-639333495682160620']


def run():
    torch.set_num_threads(2)
    samples=[rows(d) for d in folders]
    path=WORK/'pipeline.json'
    stats={}
    for model in ['trail','draw']:
        predict=predictor(model,42)
        stats[model]={}
        for seed,files in samples:
            t=time.monotonic()
            truth=[loadrow(f) for f in files]
            actions=[]
            waiting=refused=0
            for p in files:
                y=predict(p)
                ans=decode(y,(0,0,1920,1080))
                waiting+=int(wait_needed(p,ans) or not_ready(p,ans))
                refused+=int('rejected' in ans)
                actions.append(y)
            score=evaluate(truth,np.array(actions))
            score.update(waits=waiting,rejected=refused)
            stats[model][seed]=score
            print(model,seed,score['counts'],waiting,refused,round(time.monotonic()-t,1),flush=True)
            atomic(path,json.dumps(stats,indent=2))
        del predict
        gc.collect()
        torch.cuda.empty_cache()


if __name__=='__main__':run()
