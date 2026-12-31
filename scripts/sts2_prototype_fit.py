import json,torch
from sts2_rest_data import ROOT
from sts2_recovery_fit import read,samples,evaluate
from sts2_recovery_net import SpatialPrototype
from sts2_online_probe import measure,OUT

def run():
    torch.set_num_threads(2)
    first=torch.load(ROOT/'recovery-v1.pt',map_location='cpu',weights_only=True)
    net=SpatialPrototype().eval().cuda()
    weights={k:v for k,v in first['model'].items() if k.startswith(('screen.','utility.'))}
    missing,unexpected=net.load_state_dict(weights,strict=False)
    assert set(missing)=={'template','grid'} and not unexpected
    d=read('pilot')
    ids,xy=zip(*samples(d)[1])
    net.learn(d['x'][list(ids)],torch.tensor(xy,device='cuda'))
    torch.save(dict(format='prototype',model=net.state_dict()),ROOT/'recovery.pt')
    results={}
    for name in ('train','val','pilot','test'):
        results[name]=evaluate(net,read(name),name)
        print(name,results[name],flush=True)
    results['live']=[measure(net,x) for x in sorted((OUT/'camp').glob('case-*.png'))]
    print(results['live'])
    (ROOT/'metrics.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':run()
