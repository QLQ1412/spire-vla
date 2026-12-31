"""Compare three sparse experts on exactly the same completed frames."""
import torch,numpy as np
from concurrent.futures import ThreadPoolExecutor
import json,collections
from sts2_hybrid import setup,load,LAB,DATA,Calibrated,shrink,stream,read,F,save,write,sha,verify,diagnostics
from sts2_hybrid_audit import extract

def train():
    torch.manual_seed(674)
    model=load(LAB/'context.hybrid.pt')
    m=Calibrated().cuda()
    m.net.load_state_dict(model.special.net.state_dict())
    m.positions.data.copy_(model.special.positions)
    x=torch.cat([shrink(a.cuda()) for a,_,_ in stream('train')])
    keys=[(DATA/r['image']).with_suffix('.cmd').read_text().split()[1] for r in read('train')]
    # Availability is a separate label from whether the expert chose this button.
    visible=[]
    for r in read('train'):
        keys_in_frame=(DATA/r['image']).with_suffix('.state').read_text().splitlines()
        visible.append(any(k.startswith('NProceedButton:') for k in keys_in_frame)
                       and not any(k.startswith(('map:','NCardRewardAlternativeButton:')) for k in keys_in_frame))
    pos=torch.tensor([i for i,flag in enumerate(visible) if flag],device='cuda')
    hard=torch.tensor([i for i,k in enumerate(keys) if k.startswith('event:')],device='cuda')
    neg=torch.tensor([i for i,flag in enumerate(visible) if not flag],device='cuda')
    opt=torch.optim.AdamW(m.page.parameters(),lr=.002)
    for i in range(320):
        ix=torch.cat([src[torch.randint(len(src),(n,),device='cuda')] for src,n in [(pos,32),(hard,16),(neg,48)]])
        v=m.page(x[ix].permute(0,3,1,2).float()/127.5-1).flatten()
        label=(torch.arange(len(v),device='cuda')<32).float()
        loss=F.binary_cross_entropy_with_logits(v,label)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.special=m.eval()
    save(LAB/'calibrated.hybrid.pt',model)

@torch.no_grad()
def paired():
    models={k:load(LAB/(k+'.hybrid.pt')).special for k in ('context','contrast','calibrated')}
    stats={k:collections.Counter() for k in models}
    games=[]
    samples=0
    for name in ['lab-v1','continuous-v1']:
        s=json.loads((LAB.parents[1]/'sts2-selfplay'/name/'journal.json').read_bytes())
        for g in s.get('owned',s['games']):games.append(DATA/'flow-pilot'/g['batch']/g['seed'])
    games+=sorted((DATA/'flow-pilot').glob('batch-*/65FBALR39W2'))
    signal=collections.Counter()
    for d in games:
        if not (d/'ended').exists():continue
        files=[p for p in sorted(d.glob('*.state')) if p.with_suffix('.png').exists()]
        last=None
        with ThreadPoolExecutor(4) as pool:
            for i in range(0,len(files),64):
                chunk=list(pool.map(extract,files[i:i+64]))
                x=shrink(torch.tensor(np.stack([v[0] for v in chunk]),device='cuda'))
                prev=x.roll(1,0)
                if last is None:prev[0].zero_()
                else:prev[0]=last
                last=x[-1].clone()
                inputs=torch.cat([x,prev],-1)
                predictions={key:m(inputs).argmax(1).tolist() for key,m in models.items()}
                for j,(_,pts) in enumerate(chunk):
                    samples+=1
                    exists={1:any(k.endswith('I_CAN_TAKE_THEM.options.FIGHT') for k in pts),
                            2:'NConfirmButton:SelectModeConfirmButton' in pts,3:'NProceedButton:ProceedButton' in pts,
                            4:any(k.startswith('map:') for k in pts)}
                    for k,val in exists.items():signal[str(k)]+=int(val)
                    for key,p in predictions.items():
                        code=p[j]
                        if code:stats[key][('matched' if exists[code] else 'conflict')+str(code)]+=1
    print(samples,stats,flush=True)
    return dict(n=samples,stats=stats,present=signal,folders=[d.parent.name for d in games])

if __name__=='__main__':
    setup()
    train()
    report=paired()
    m=load(LAB/'calibrated.hybrid.pt')
    report['sha']=sha(LAB/'calibrated.hybrid.pt')
    for part in ['val','test']:
        report[part]=verify(m,part)
        print(part,report[part],flush=True)
    torch.cuda.empty_cache()
    report['diagnostics']=diagnostics(m)
    write(LAB/'calibrated.json',report)
