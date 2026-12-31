"""Compare screenshot policies on the same later teacher trajectories, without task routing."""
import json
import torch
import numpy as np
from sts2_unified import selected,ROOT,read,atomic
from sts2_unified_cache import prepare,encoder,project,projection,DATA
from sts2_mouse_infer import decode,steady_click
from sts2_fast_replay import rows,loadrow,evaluate
from sts2_pipeline_compare import folders
from sts2_flow_eval import seeds


@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    models={v:selected(v) for v in ['shared','context','supervised','auxiliary']}
    previous=set.union(*(seeds(read(k)) for k in ['train','val','test']))
    embed=encoder('cuda')
    proj=projection()
    report={}
    for folder in folders:
        seed,paths=rows(folder)
        if seed in previous: raise ValueError('Seed overlap')
        truth=[loadrow(p) for p in paths]
        outputs={k:[] for k in models}
        for i in range(0,len(paths),6):
            pairs=[prepare((p.relative_to(DATA),True)) for p in paths[i:i+6]]
            x=torch.from_numpy(np.stack([a for a,_ in pairs])).cuda()
            q=project(embed([b for _,b in pairs]),proj).half()
            for k,net in models.items():
                outputs[k].extend(steady_click(a) for a in net.sample(x,q).cpu().numpy())
        report[seed]={}
        for k,a in outputs.items():
            refused=sum('rejected' in decode(y,(0,0,1920,1080)) for y in a)
            metrics=evaluate(truth,np.array(a))['counts']
            report[seed][k]=dict(metrics,rejected=refused)
            print(seed,k,report[seed][k],flush=True)
    atomic(ROOT/'replay.json',json.dumps(report,indent=2))


if __name__=='__main__':run()
