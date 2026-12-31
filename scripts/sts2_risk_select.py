"""Select an ensemble by validation data only. Use in the audit process, never the actor."""
import json,statistics
import torch
from torch.nn import functional as F
from sts2_threat_trial import Spatial,Threat,ROOT,online,prepare,cases,split
from sts2_turn_fit import auc
from sts2_online_env import write
from sts2_threat_pairs import pairs
from sts2_turn_data import image

TRIALS=ROOT/'trials'
def select(scores):
    families={}
    for name,row in scores.items():
        if name=='existing':continue
        key=name.rsplit('-',1)[0]
        families.setdefault(key,[]).append(name)
    if len(families)!=4 or any(len(v)!=3 for v in families.values()):raise ValueError('Incomplete sweep')
    def val_cost(names):return statistics.mean(scores[n]['cost'] for n in names)
    return min(families.values(),key=val_cost),{k:{
        part:{metric:statistics.mean(scores[n][part][metric] for n in names) for metric in ('mae','auc','bce')}
        for part in ('val','test','online')} for k,names in families.items()}

def load(name,device):
    net=Threat()
    if name.startswith('spatial1-'):net.enemy,net.shield,net.card=Spatial(),Spatial(),Spatial()
    path=ROOT/'threat.pt' if name=='existing' else TRIALS/(name+'.pt')
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return net.to(device).eval()

@torch.no_grad()
def predict(net,x,xy):
    return torch.cat([torch.stack(net.estimate(net(b,p[:,None])),1).squeeze(-1)
        for b,p in zip(x.split(48),xy.split(48))])

def metrics(y,loss):
    loss=loss.float()
    risk=y[:,0].clamp(.001,.999)
    hit=(loss>0).float()
    return dict(n=len(y),auc=auc(risk,hit),mae=float((y[:,1]-loss).abs().mean()),
        bce=float(F.binary_cross_entropy(risk,hit)),observed=float(loss.mean()),predicted=float(y[:,1].mean()))

@torch.no_grad()
def disagreement(members):
    eligible={r['path'] for r in cases()}
    models=[load(k,'cuda') for k in ['existing']+members]
    record=[]
    for tag,a,b in pairs():
        steps=[a['step'],b['step']]
        if tag=='train' or any(s['image'] not in eligible for s in steps):continue
        x=torch.stack([image(s['image']) for s in steps]).cuda()
        xy=torch.tensor([s['xy'] for s in steps],device='cuda')
        predictions=torch.stack([m.estimate(m(x,xy[None].expand(2,-1,-1)))[1] for m in models])
        diff=predictions[:,:,1]-predictions[:,:,0]
        row=dict(split=tag,final=a['final'] and b['final'])
        for key,v in [('existing',diff[0]),('ensemble',diff[1:].mean(0))]:
            row[key]=dict(correct=bool(v.mean()>0),both=bool(v.min()>0),delta=v.tolist())
        record.append(row)
    return record

def main():
    torch.set_num_threads(2)
    results=json.loads((TRIALS/'scores.json').read_bytes())
    members,summary=select(results['results'])
    report=dict(members=members,families=summary,peak_mb=results['peak_mb'],seconds=results['seconds'])
    print(members,flush=True)
    for name in ('val','test','online'):
        d=online() if name=='online' else prepare([r for r in cases() if split(r['seed'])==name and r['final']])
        loss=d['stats'][:,3]
        def evaluate(ids):
            guesses=torch.stack([predict(load(tag,'cuda'),d['image'],d['xy']) for tag in ids]).mean(0)
            return metrics(guesses,loss)
        report[name]=dict(existing=evaluate(['existing']),ensemble=evaluate(members))
        print(name,report[name],flush=True)
    report['pairs']=disagreement(members)
    write(TRIALS/'selection.json',report)
if __name__=='__main__':main()
