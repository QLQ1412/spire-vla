"""Predict threat/defense separately using only pixels and a proposed gesture."""
import torch,json,time
from torch import nn
from torch.nn import functional as F
from sts2_turn_net import layer
from sts2_turn_fit import dataset,auc,ROOT

class Estimate(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision=nn.Sequential(layer(3,12,2),layer(12,16),layer(16,24,2),layer(24,32,2),layer(32,40))
        self.out=nn.Sequential(nn.Linear(80,64),nn.SiLU(),nn.Dropout(.12),nn.Linear(64,25))
    def forward(self,x):
        z=self.vision(x).flatten(2)
        return self.out(torch.cat([z.mean(2),z.amax(2)],-1))

class Threat(nn.Module):
    def __init__(self):
        super().__init__()
        self.enemy=Estimate()
        self.shield=Estimate()
        self.card=Estimate()
        y,x=torch.meshgrid(torch.linspace(-1,1,44),torch.linspace(-1,1,44),indexing='ij')
        self.register_buffer('offset',torch.stack([x*.05,y*.12-.045],-1))
        self.register_buffer('levels',torch.arange(25).float())
    def forward(self,x,xy):
        b,k,_=xy.shape
        rgb=x.permute(0,3,1,2).float()/127.5-1
        enemy=self.enemy(rgb[:,:,18:136,144:])
        block=self.shield(rgb[:,:,116:178,20:166])
        grid=(xy[...,None,None,:2]+self.offset).reshape(b,k*44,44,2)
        patches=F.grid_sample(rgb,grid*2-1,align_corners=False,padding_mode='border')
        card=self.card(patches.view(b,3,k,44,44).transpose(1,2).reshape(b*k,3,44,44)).view(b,k,25)
        return enemy,block,card
    def estimate(self,out):
        e,b,c=out
        # Compare distributions of likely incoming damage with observed and added defense.
        survival=1-e.softmax(-1).cumsum(-1)
        threshold=(self.levels[:,None]+self.levels).clamp_max(24).long()
        risk=torch.bmm(b.softmax(-1)[:,None],survival[:,threshold]).squeeze(1)
        tail=survival.flip(1).cumsum(1).flip(1)
        hp=torch.bmm(b.softmax(-1)[:,None],tail[:,threshold]).squeeze(1)
        return (risk[:,None]*c.softmax(-1)).sum(-1),(hp[:,None]*c.softmax(-1)).sum(-1)

def annotate(d):
    rows={}
    for turn in map(json.loads,(ROOT/'turns.jsonl').read_bytes().splitlines()):
        for step in turn['steps']:
            if not turn['steps']:continue
            first=step['before']
            end=turn['steps'][-1]['before']
            same=set(end['enemy'])==set(first['enemy']) and first['hp']==end['hp']
            rows[step['image']]=[end['block'],first['block'],max(0,step['shield']),turn['loss'],int(same)]
    return torch.tensor([rows[p] for p in d],device='cuda')

def prepared(split):
    d=torch.load(ROOT/(split+'.pt'),map_location='cpu',weights_only=True)
    d['stats']=annotate(d.pop('paths'))
    return {k:v.cuda() for k,v in d.items()}

def loss_fn(out,stats,valid,final):
    e,b,c=out
    end,initial,added,loss,clean=stats.T
    levels=torch.arange(25,device=e.device)
    # When a turn loses no health, only an upper bound is known for incoming damage.
    exact=F.cross_entropy(e,(end+loss).clamp(0,24),reduction='none')
    censored=e.logsumexp(1)-e.masked_fill(levels[None]>end[:,None],-1e4).logsumexp(1)
    mask=valid.float()*clean*(1+final.float())
    threat=(torch.where(loss>0,exact,censored)*mask).sum()/mask.sum().clamp_min(1)
    return threat+F.cross_entropy(b,initial.clamp(0,24))+F.cross_entropy(c[:,0],added.clamp(0,24))

@torch.no_grad()
def evaluate(net,d):
    net.eval()
    e,b,c=map(torch.cat,zip(*(net(x,p[:,None]) for x,p in zip(d['image'].split(96),d['xy'].split(96)))))
    risk,hp=net.estimate((e,b,c))
    risk=risk[:,0].clamp(.001,.999)
    y=d['target'][:,5]
    end,initial,added,loss,clean=d['stats'].T
    r=dict(shield_before_mae=float(((b.softmax(-1)@net.levels)-initial).abs().mean()),
        shield_gain_mae=float(((c[:,0].softmax(-1)@net.levels)-added).abs().mean()))
    for k in ('valid','final'):
        mask=d[k]
        r[k]=dict(n=int(mask.sum()),auc=auc(risk[mask],y[mask]),
                  bce=float(F.binary_cross_entropy(risk[mask],y[mask])),
                  mae=float((hp[mask,0]-loss[mask]).abs().mean()))
    return r

def run():
    torch.set_num_threads(2)
    torch.manual_seed(937)
    start=time.monotonic()
    tr,val,test=map(prepared,['train','val','test'])
    net=Threat().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0015)
    history=[]
    best=1e9
    for epoch in range(18):
        if epoch==13:opt.param_groups[0]['lr']=.0004
        net.train()
        for i in torch.randperm(len(tr['xy']),device='cuda').split(96):
            x=tr['image'][i].float()*torch.empty(len(i),1,1,1,device='cuda').uniform_(.8,1.1)
            dy,dx=torch.randint(-3,4,(2,)).tolist()
            xy=tr['xy'][i]+x.new_tensor([dx/384,dy/216]*2)
            loss=loss_fn(net(x.roll((dy,dx),(1,2)),xy[:,None]),tr['stats'][i],tr['valid'][i],tr['final'][i])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        result=evaluate(net,val)
        history.append(result)
        value=result['final']['bce']
        if value<best:
            best=value
            selected=epoch+1
            torch.save(net.state_dict(),ROOT/'threat.pt')
        if epoch%4==0:print(epoch+1,result['final'],flush=True)
    net.load_state_dict(torch.load(ROOT/'threat.pt',weights_only=True))
    report=dict(history=history,selected=selected,test=evaluate(net,test),seconds=time.monotonic()-start)
    print(selected,report['test'],flush=True)
    (ROOT/'threat.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':run()
