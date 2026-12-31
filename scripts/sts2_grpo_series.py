"""Resumable on-policy series. Never promote experimental weights to deployment."""
import argparse,hashlib,json,os,shutil,time,uuid
from pathlib import Path
import torch
from sts2_combat_grpo import OUT,ROOT,model,run,vision,base_sha,atomic
from sts2_unified import measure,data

BANK=ROOT.parent/'teacher-639333701136443469'/'nodes'
TRAIN=[2,5,8,3,12,1]
VALID=[9,14]
TEST=[15,17]
INITIAL=OUT/'1797775031974816500'/'candidate.pt'


def node(floor):
    p,=BANK.glob(f'0-{floor}-*.save')
    return p


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(args):
    session=uuid.uuid4().hex
    try:
        series(args,session)
    finally:
        atomic(ROOT/(session+'.close'),'done')


def series(args,session):
    dest=OUT/args.series
    dest.mkdir(exist_ok=True)
    deadline=time.monotonic()+60*args.minutes
    stages=[]
    def assess(stage,nodes):
        for floor in nodes:
            for who in ['base','new']:
                stages.append((stage,floor,who))
    for epoch in range(args.epochs):
        for floor in TRAIN:stages.append(('train',floor,'new'))
        assess('val',VALID)
    assess('test',TEST)
    cfg=dict(train=TRAIN,development=VALID,test=TEST,base=base_sha(),initial=digest(INITIAL),
             snapshots={str(n):digest(node(n)) for n in TRAIN+VALID+TEST},group=args.group,stages=stages)
    cfg_file=dest/'config.json'
    if not args.turn_only:cfg['full_combat']=True
    raw=json.dumps(cfg,indent=2)
    if cfg_file.exists() and cfg_file.read_text()!=raw:raise ValueError('Series config mismatch')
    atomic(cfg_file,raw)
    current=INITIAL
    val=data('val')
    encode=None
    report=[]
    for i,(kind,floor,who) in enumerate(stages):
        folder=dest/f'{i:03d}-{kind}-{floor}-{who}'
        marker=folder/'audit.json'
        if marker.exists():
            record=json.loads(marker.read_bytes())
            if record['before']!=digest(current):raise ValueError('Broken checkpoint chain')
        else:
            if time.monotonic()>deadline or (OUT/'pause').exists() or (ROOT/'stop').exists():
                print('Paused before',i,flush=True)
                return
            if shutil.disk_usage(dest).free<17_000_000_000:raise ValueError('Disk reserve')
            print('stage',i,kind,floor,who,flush=True)
            if folder.exists() and not (folder/'result.json').exists():
                folder.rename(folder.with_name(folder.name+'-incomplete-'+str(time.time_ns())))
            if not folder.exists():
                if encode is None:encode=vision()
                run(node(floor),args.group if kind=='train' else 1,7100+i,args.shell,
                    candidate=current if who=='new' else None,encode=encode,folder=folder,
                    session=session,full=not args.turn_only,
                    greedy=kind!='train',wide=True,explore=kind=='train' and (i>=3 or args.series!='series-01'))
            record=json.loads((folder/'result.json').read_bytes())
            record.update(before=digest(current),kind=kind,floor=floor,who=who,index=i)
            candidate=folder/'candidate.pt'
            accept=False
            if kind=='train' and candidate.exists():
                score,_=measure(model(candidate),val)
                record['imitation']=score
                accept=score['hit']>=373 and score['rejected']==0 and score['click_hit']>=207
            record.update(accepted=accept,after=digest(candidate if accept else current))
            atomic(marker,json.dumps(record,indent=2))
        if record['accepted']:current=folder/'candidate.pt'
        if digest(current)!=record['after']:raise ValueError('Checkpoint changed')
        report.append(record)
        atomic(dest/'progress.json',json.dumps(dict(current=str(current),done=len(report),
             total=len(stages),history=report),indent=2))
        print('checkpoint',i,record['accepted'],current,flush=True)
    print('Series complete',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--shell',default='pwsh')
    parser.add_argument('--group',type=int,choices=range(2,13),default=6)
    parser.add_argument('--series',default='series-combat-01')
    parser.add_argument('--turn-only',action='store_true',help='Legacy one-turn diagnostic or continuation')
    parser.add_argument('--epochs',type=int,choices=range(1,7),default=2)
    parser.add_argument('--minutes',type=int,default=270)
    args=parser.parse_args()
    if not args.series.isascii() or not args.series.replace('-','').isalnum():parser.error('Invalid series')
    main(args)
