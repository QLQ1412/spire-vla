"""Failure-driven combat practice. One game process across all groups and evaluations."""
import argparse,json,time,uuid,shutil
from pathlib import Path
import torch
from sts2_combat_grpo import ROOT,OUT,run,vision,model,atomic
from sts2_unified import measure,data
from sts2_grpo_series import digest


def practice(args):
    torch.set_num_threads(3)
    session=uuid.uuid4().hex
    base=OUT/('practice-'+session)
    base.mkdir()
    net_path=args.start
    rows=[]
    end=time.monotonic()+60*args.minutes
    val=data('val')
    encode=vision()
    def record():
        atomic(base/'progress.json',json.dumps(dict(session=session,current=str(net_path) if net_path else None,
             history=rows),indent=2))
    def once(snapshot,mode,checkpoint,group):
        if time.monotonic()>end or (base/'pause').exists() or (ROOT/'stop').exists():
            raise InterruptedError('Pause before next group')
        if shutil.disk_usage(base).free<17_000_000_000:raise OSError('Disk reserve')
        i=len(rows)
        folder=base/f'{i:03d}-{mode}'
        results,info=run(snapshot,group,32000+i,args.shell,folder=folder,encode=encode,
                         candidate=checkpoint,greedy=mode!='train',explore=mode=='train',
                         session=session,full=True,wide=True)
        row=dict(stage=i,node=str(snapshot),mode=mode,results=results,update=info)
        rows.append(row)
        record()
        return folder,row
    try:
        for snapshot in args.snapshots:
            _,row=once(snapshot,'baseline',net_path,1)
            best=row['results'][0]
            for j in range(args.attempts):
                if best['reason']=='win' and best['hp']>=args.min_hp:break
                folder,row=once(snapshot,'train',net_path,args.group)
                path=folder/'candidate.pt'
                if not path.exists():continue
                stats,_=measure(model(path),val)
                row['imitation']=stats
                record()
                if stats['hit']<373 or stats['click_hit']<207 or stats['rejected']:continue
                _,trial=once(snapshot,'retry',path,1)
                score=trial['results'][0]
                trial['accepted']=score['reward']>=best['reward']
                if trial['accepted']:
                    net_path=path
                    best=score
                record()
            if best['reason']!='win':
                print('Not passed. Checkpoint kept for retry.',flush=True)
                break
    finally:
        atomic(ROOT/(session+'.close'),'done')
        record()
        print(base,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('snapshots',type=Path,nargs='+')
    p.add_argument('--shell',default='pwsh')
    p.add_argument('--start',type=Path)
    p.add_argument('--attempts',type=int,choices=range(1,9),default=2)
    p.add_argument('--group',type=int,choices=range(2,9),default=4)
    p.add_argument('--minutes',type=int,default=120)
    p.add_argument('--min-hp',type=int,default=1)
    args=p.parse_args()
    practice(args)
