"""Plan and verify isolated STS2 node rollouts. No desktop input."""
from pathlib import Path
import argparse,json,hashlib,re
from sts2_mouse_queue import DATA,atomic

ROOT=DATA/'nodes'
DEMO={'prefix':['hand:3:DEFEND_IRONCLAD playzone'],
      'branches':[['hand:0:BASH enemy:1:CORPSE_SLUG:25'],
                  ['hand:2:STRIKE_IRONCLAD enemy:2:CORPSE_SLUG:27'],
                  ['hand:0:BASH enemy:1:CORPSE_SLUG:25']]}


def validate(plan):
    branches=plan['branches']
    if not isinstance(branches,list) or not 1<=len(branches)<=32:raise ValueError('1 to 32 branches required')
    for group in [plan['prefix'],*branches]:
        if not isinstance(group,list) or len(group)>128:raise ValueError('Invalid action list')
        for a in group:
            if isinstance(a,str):
                if not re.fullmatch(r'[\w:.,-]+(?: [\w:.,-]+)?',a):raise ValueError('Invalid control')
                continue
            from sts2_mouse_infer import decode
            g=decode(a,(0,0,1920,1080))
            if 'rejected' in g or any(a[i][1]<.12 for i,e in enumerate(g['events']) if e['kind']!='move'):
                raise ValueError('Invalid mouse path')


def prepare(snapshot=None,plan=None):
    ROOT.mkdir(exist_ok=True)
    if (ROOT/'request.json').exists() or (ROOT/'stop').exists():raise ValueError('Pending request or stop flag')
    if snapshot:
        p=Path(snapshot).resolve(strict=True)
        if not p.is_relative_to(DATA.resolve()) or p.parent.name!='nodes' or p.suffix!='.save':
            raise ValueError('Only local experiment nodes allowed')
        raw=p.read_bytes()
        s=json.loads(raw)
        if s['game_mode']!='standard' or not s['visited_map_coords'] or len(s['players'])!=1:
            raise ValueError('Not a single-player standard node')
        config=json.loads(Path(plan).read_bytes()) if plan else dict(prefix=[],branches=[[],[]])
        job=dict(bootstrap=False,seed=s['rng']['seed'],snapshot=s,snapshot_sha256=hashlib.sha256(raw).hexdigest())
    else:
        if plan:raise ValueError('Custom plan requires snapshot')
        job=dict(bootstrap=True,seed='AAEE3592132')
        config=DEMO
    validate(config)
    if config.get('online'):
        if not snapshot or config['prefix'] or any(config['branches']):raise ValueError('Expected empty online branches')
        job['online']=True
        job['max_actions']=int(config.get('max_actions',8))
        if not 1<=job['max_actions']<=160:raise ValueError('Invalid action budget')
    job.update(prefix=config['prefix'],branches=config['branches'])
    atomic(ROOT/'request.json',json.dumps(job,allow_nan=False))


def list_nodes():
    for pattern in ('teacher-*/nodes/*.save','flow-pilot/batch-*/*/nodes/*.save','nodes/run-*/original/nodes/*.save'):
        for path in sorted(DATA.glob(pattern)):
            s=json.loads(path.read_bytes())
            p=s['players'][0]
            print(s['rng']['seed'],'act',s['current_act_index']+1,'node',len(s['visited_map_coords']),
                  'hp',p['current_hp'],'gold',p['gold'],path.relative_to(DATA.parents[1]))


def verify(d):
    if (d/'error.log').exists():raise RuntimeError((d/'error.log').read_text())
    job=json.loads((d/'request.json').read_bytes())
    folders=sorted(d.glob('branch-*'))
    if len(folders)!=len(job['branches']) or int((d/'done').read_text())!=len(folders):raise ValueError('Incomplete')
    def sig(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    def common(name):
        hashes={sig(f/name) for f in folders}
        if len(hashes)!=1:raise ValueError('Mismatch '+name)
        return hashes.pop()
    report=dict(seed=job['seed'],branches=len(folders),entry=common('entry.signature'),fork=common('fork.signature'))
    for i in range(len(job['prefix'])):common(f'prefix-{i+1}.signature')
    online=job.get('online',False)
    lengths=[int((f/'finished').read_text()) if online else len(b) for f,b in zip(folders,job['branches'],strict=True)]
    ends=[sig(f/(f'action-{n}.signature' if n else 'fork.signature')) for f,n in zip(folders,lengths,strict=True)]
    report['steps']=lengths
    if (d/'game.pid').exists():report['game_pid']=int((d/'game.pid').read_text())
    report['outcomes']=ends
    observed={}
    for branch,end in zip(job['branches'],ends,strict=True):
        key=json.dumps(branch,sort_keys=True)
        if not online and observed.setdefault(key,end)!=end:raise ValueError('Repeated actions diverged')
    report['changed']=[end!=report['fork'] for end in ends]
    report['prefix_length']=len(job['prefix'])
    report['snapshot_sha256']=job.get('snapshot_sha256') or sig(next((d/'original/nodes').glob('*.save')))
    if job['bootstrap']:
        if sig(d/'original/entry.signature')!=report['entry'] or report['entry']==report['fork']:
            raise ValueError('Entry or prefix did not match')
        if ends[0]!=ends[2] or ends[0]==ends[1] or report['fork'] in ends:raise ValueError('Branch replay failed')
    atomic(d/'verification.json',json.dumps(report,indent=2))
    print(report)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--snapshot')
    p.add_argument('--plan')
    p.add_argument('--verify',type=Path)
    p.add_argument('--list',action='store_true')
    args=p.parse_args()
    if args.list:list_nodes()
    elif args.verify:verify(args.verify)
    else:prepare(args.snapshot,args.plan)
