from sts2_rest_data import ROOT,DATA,torch
from sts2_online_policy import Actor
from sts2_online_env import OUT

class Log:
    def reset(self):pass
    def __call__(self,path,h,f,p,d):
        self.data=(p+d).cpu()[0],((f[0,:,-4:]+1)/2).cpu()
        return p

def run():
    torch.set_num_threads(2)
    log=Log()
    net=Actor(log)
    net.head.load_state_dict(torch.load(OUT/'group8.pt',weights_only=True,map_location='cpu')['head'])
    for name in ('pilot','train','test'):
        ds=torch.load(ROOT/(name+'.pt'),weights_only=True)
        z=[]
        for i,(a,y,m) in enumerate(ds['meta'].tolist()):
            if not y:continue
            path=DATA/ds['paths'][i]
            if 'NProceed' in path.with_suffix('.state').read_text():continue
            net.reset()
            log.data=None
            raw,_=net.act(path)
            if log.data:z.append((a,*log.data))
        print(name,len(z))
        for a,p,f in z[:1]:print(a,p,f)
        for low in (True,False):
            rows=[(p,f) for a,p,f in z if (a<=48)==low]
            if not rows:continue
            p,f=map(torch.stack,zip(*rows))
            b=(f[:,:,:2]-f.new_tensor([.41,.31])).norm(dim=-1)<.05
            print(name,low,len(b),int(b.any(1).sum()),int((b&(p>-100)).any(1).sum()),int(b[torch.arange(len(p)),p.argmax(1)].sum()))
if __name__=='__main__':run()
