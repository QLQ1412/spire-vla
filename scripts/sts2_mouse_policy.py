"""Train on verified replay sessions or predict from one screenshot."""
import argparse,json
import torch
from torch import nn
import torch.nn.functional as F
from sts2_pixels import OUT,encoder,encode,Image

class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.Sequential(nn.LayerNorm(2048),nn.Linear(2048,96),nn.GELU())
        self.spatial=nn.Sequential(nn.Conv2d(98,96,3,padding=1),nn.GELU(),nn.Dropout2d(.1),
                                   nn.Conv2d(96,96,3,padding=1),nn.GELU())
        self.points=nn.Conv2d(96,6,1)
        self.mode=nn.Linear(96,1)
        self.flow=nn.Sequential(nn.Linear(96+32+6,256),nn.SiLU(),nn.Linear(256,256),nn.SiLU(),nn.Linear(256,32))
        y,x=torch.meshgrid(torch.arange(9),torch.arange(16),indexing='ij')
        self.register_buffer('grid',torch.stack([x,y],-1).reshape(144,2).float())
        self.register_buffer('size',torch.tensor([16.,9.]))

    def forward(self,x):
        pos=(self.grid+.5)/self.size
        h=torch.cat([self.project(x),pos.expand(len(x),-1,-1)],2)
        h=self.spatial(h.transpose(1,2).reshape(len(x),98,9,16))
        z=h.mean((2,3))
        p=self.points(h).reshape(len(x),2,3,144)
        return z,self.mode(z).flatten(),p[:,:,0],p[:,:,1:].transpose(2,3).sigmoid()

    def velocity(self,z,ends,drag,path,t):
        return self.flow(torch.cat([z,ends.flatten(1),drag[:,None],path.flatten(1),t],1)).view(-1,16,2)

    @torch.no_grad()
    def predict(self,x):
        z,m,l,o=self(x)
        drag=(m>0).float()
        i=l.argmax(-1)
        ends=(self.grid[i]+o.gather(2,i[:,:,None,None].expand(-1,-1,1,2)).squeeze(2))/self.size
        ends[:,1]=torch.where(drag[:,None].bool(),ends[:,1],ends[:,0])
        # Fixed initial noise makes repeated decisions reproducible.
        a=torch.randn((1,16,2),generator=torch.Generator().manual_seed(7)).to(z).expand(len(x),-1,-1)
        for step in range(10):
            a=a+self.velocity(z,ends,drag,a,z.new_full((len(x),1),step/10))/10
        u=torch.linspace(0,1,16,device=z.device)[None,:,None]
        line=ends[:,:1]*(1-u)+ends[:,1:] * u
        residual=a-(a[:,:1]*(1-u)+a[:, -1:]*u)
        return drag,(line+residual.clamp(-.025,.025)*drag[:,None,None]).clamp(0,1)

def train():
    torch.manual_seed(42)
    x,rows=torch.load(OUT/'features.pt',weights_only=True)
    x=x.cuda().float()
    y=torch.tensor([r['path'] for r in rows],device='cuda',dtype=torch.float32)
    drag=torch.tensor([r['drag'] for r in rows],device='cuda',dtype=torch.float32)
    seeds=list(dict.fromkeys(r['seed'] for r in rows))
    split=torch.tensor([seeds.index(r['seed']) for r in rows],device='cuda')
    tr=(split>=2).nonzero().flatten()
    net=Policy().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    def evaluate(mask):
        net.eval()
        d,p=net.predict(x[mask])
        err=(p[:,[0,-1]]-y[mask][:,[0,-1]]).abs()
        ok=(d==drag[mask]) & (err.amax((1,2))<.05)
        return dict(n=len(d),mode=(d==drag[mask]).float().mean().item(),within_5pct=ok.float().mean().item(),
                    mae=err.mean().item())
    best=-1e6
    for epoch in range(30):
        net.train()
        for i in tr[torch.randperm(len(tr))].split(32):
            z,m,l,o=net(x[i])
            a=y[i]
            ends=a[:,[0,-1]]
            cells=(ends*net.size).long().minimum(net.size.long()-1)
            idx=cells[:,:,0]+cells[:,:,1]*16
            off=o.gather(2,idx[:,:,None,None].expand(-1,-1,1,2)).squeeze(2)
            t=torch.rand(len(i),1,device='cuda')
            noise=torch.randn_like(a)
            v=net.velocity(z,ends,drag[i],torch.lerp(noise,a,t[:,:,None]),t)
            loss=F.cross_entropy(l.flatten(0,1),idx.flatten())+F.binary_cross_entropy_with_logits(m,drag[i])
            loss=loss+3*F.mse_loss(off,ends*net.size-cells)+F.mse_loss(v,a-noise)
            opt.zero_grad()
            loss.backward()
            opt.step()
        metrics=evaluate(split==1)
        score=metrics['within_5pct']-metrics['mae']
        if score>best:
            best=score
            torch.save(net.state_dict(),OUT/'best.pt')
            selected=epoch+1
        if epoch%5==0: print(epoch+1,metrics,flush=True)
    net.load_state_dict(torch.load(OUT/'best.pt',weights_only=True))
    report=dict(train=len(tr),validation=evaluate(split==1),test=evaluate(split==0),epoch=selected,test_seed=seeds[0])
    (OUT/'metrics.json').write_text(json.dumps(report,indent=2))
    print(report)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--train',action='store_true')
    group.add_argument('--image')
    args=parser.parse_args()
    if args.train:
        train()
    else:
        im=Image.open(args.image)
        net=Policy().cuda().eval()
        net.load_state_dict(torch.load(OUT/'best.pt',weights_only=True))
        drag,path=net.predict(encode(encoder(),[im]).float())
        pts=(path[0]*path.new_tensor([im.width-1,im.height-1])).round().int().tolist()
        events=[['move',*pts[0]],['down',*pts[0]]]
        if drag.item():events.extend(['move',*p] for p in pts[1:])
        events.append(['up',*pts[-1]])
        print(json.dumps(dict(viewport=im.size,events=events)))
