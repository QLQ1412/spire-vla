"""Check for label-correlated markings. Sidecars are used only to evaluate or train offline."""
from collections import Counter
import json
import torch
from PIL import Image
from sts2_lab_route import setup,dataset,prepare,Route,LAB,DATA,read,write,assess,fit

def live():
    from sts2_unified_cache import small
    imgs,pts,ids,keys=[],[],[],[]
    for f in sorted((DATA/'flow-pilot').glob('batch-*/*/*.state')):
        try:
            opts=[s.split() for s in f.read_text().splitlines() if s.startswith('map:')]
            if not opts or not f.with_suffix('.ack').exists():continue
            with Image.open(f.with_suffix('.png')) as im: x=torch.from_numpy(small(im))
        except FileNotFoundError:continue
        imgs.append(x)
        pts.append([[int(a)/1920,int(b)/1080] for k,a,b in opts]+[[0.,0.]]*(5-len(opts)))
        ids.append(str(f.relative_to(DATA).with_suffix('.png')))
        keys.append([k for k,a,b in opts])
    return dict(x=torch.stack(imgs),points=torch.tensor(pts),ids=ids,keys=keys)

def counts(d):
    # Sample an annulus around each labeled point at the input resolution.
    y,x=torch.meshgrid(torch.arange(-13,14),torch.arange(-13,14),indexing='ij')
    p=d['points']*torch.tensor([384,216])
    idx=p.long()[:,:,None,None]+torch.stack([x,y],-1)
    radial=(((idx+.5-p[:,:,None,None])*5)**2).sum(-1)
    xy=idx.clamp_min(0).minimum(torch.tensor([383,215]))
    r,g,b=d['x'][torch.arange(len(p))[:,None,None,None],xy[...,1],xy[...,0]].short().unbind(-1)
    red=(r>g+18)&(r>b+12)&(r<200)
    return (red&(radial>35**2)&(radial<65**2)).sum((-1,-2)).masked_fill(p[:,:,0]<=0,-1)

def mark(name,d):
    v=counts(d)
    m=v[:,1]>=0
    seen=v.amax(1)>=60
    result=dict(n=len(v),multi=int(m.sum()),multiple_marked=int((seen&m).sum()),marked=int(seen.sum()))
    if name!='live':
        result.update(strict_win=int((v[m,0]>v[m,1:].amax(1)).sum()),
                      marked_other=int((v[m,1:].amax(1)>=60).sum()),marked_goal=int((v[m,0]>=60).sum()))
        rows=[r['image'] for r in read(name) if (DATA/r['image']).with_suffix('.cmd').read_text().split()[1].startswith('map:')]
        assert len(rows)==len(v)
        write(LAB/(name+'-map-audit.json'),[dict(image=f,counts=s,exclude_from_raw_map_training=True) for f,s in zip(rows,v.tolist())])
    else:
        result['batches']=len(set(f.split('\\')[1] for f in d['ids']))
        write(LAB/'live-map-audit.json',[dict(image=f,counts=s,options=k) for f,s,k in zip(d['ids'],v.tolist(),d['keys'])])
    return result

def cut(ds,mode):
    patches,valid,prob=ds
    a=torch.linspace(-1,1,32,device=patches.device)
    y,x=torch.meshgrid(a,a,indexing='ij')
    radius=torch.stack([(x*60).square()+(y*60).square(),(x*300).square()+(y*300-210).square()])
    mask=((radius>=37**2)&(radius<=63**2)).repeat_interleave(3,0)
    alt=patches.clone()
    if mode=='swap':alt[:,:2]=patches[:,:2].flip(1)
    elif mode=='mask':alt.fill_(.24)
    elif mode=='icon':
        mask=(radius>=32**2).repeat_interleave(3,0)
        alt.fill_(.24)
    else:raise ValueError(mode)
    return torch.where(mask,alt,patches),valid,prob

def run():
    setup()
    report={}
    for name in ('train','val','test','live'):
        d=live() if name=='live' else dataset(name)
        report[name]=mark(name,d)
        print(name,report[name],flush=True)
        if name=='train':train=prepare(d)
        if name=='test':test=prepare(d)
        write(LAB/'markers.json',report)
    ids=torch.where(test[1].sum(1)>1)[0]
    models=[]
    for i in range(3):
        model=Route().cuda().eval()
        model.load_state_dict(torch.load(LAB/f'route-{i}.pt',weights_only=True,map_location='cpu'))
        models.append(model)
    report['frozen']={t:assess(cut(test,t) if t else test,ids,models) for t in ('','mask','swap','icon')}
    print(report['frozen'],flush=True)
    report['retrain']={}
    for mode in ('mask','icon'):
        data=cut(train,mode)
        nets=[fit(data,torch.where(data[1].sum(1)>1)[0],s,False) for s in (42,73,137)]
        report['retrain'][mode]=assess(cut(test,mode),ids,nets)
    write(LAB/'markers.json',report)
    print(report['retrain'])
if __name__=='__main__':run()
