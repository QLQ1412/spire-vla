"""Isolated, offline candidate-level cross-attention, with or without visual history."""
import json,time,copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from sts2_bbm_eval import ROOT,semantic,values
from sts2_bbm import gestures
from sts2_lab import LAB,stream,read,sha
from sts2_lab_runtime import load
from sts2_lab_rank import propose
from sts2_lab_temporal import predecessor

class Context(nn.Module):
    def __init__(self):
        super().__init__()
        self.frame=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,64))
        self.local=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,48))
        self.slot=nn.Sequential(nn.Linear(100+48,64),nn.LayerNorm(64),nn.SiLU(),nn.Dropout(.1))
        self.space=nn.Parameter(torch.randn(1,1,6,64)*.03)
        self.when=nn.Parameter(torch.randn(1,5,1,64)*.03)
        self.query=nn.MultiheadAttention(64,4,.1,batch_first=True)
        self.compare=nn.TransformerEncoderLayer(64,4,128,.12,batch_first=True,norm_first=True)
        self.readout=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,1))
    def forward(self,f,local,history,mask):
        # The first six tokens always come from the current screenshot.
        memory=self.frame(history.float())+self.space+self.when[:,:history.size(1)]
        q=self.slot(torch.cat([f,self.local(local.float())],-1))
        tokens=memory.flatten(1,2)
        z=self.query(q,tokens,tokens,key_padding_mask=mask.repeat_interleave(6,1),need_weights=False)[0]
        return self.readout(self.compare(q+z)).squeeze(-1)

@torch.no_grad()
def inputs(split):
    rows=read(split)
    if split=='train':
        model=load(LAB/'rank.student.pt')
    else:
        obj=torch.load(ROOT/(split+'.pt'),map_location='cpu',weights_only=True)
        assert obj['manifest']==sha(LAB.parent/f'act1-{split}.jsonl')
        data=obj['data']
    pooled=[]
    local=[]
    feats=[]
    prior=[]
    start=0
    for x,q,_ in stream(split):
        for a,b in zip(x.split(24),q.split(24)):
            if split=='train':
                _,xy,p,l,_=propose(model.net,a.cuda(),None)
                f=torch.cat([F.layer_norm(l,(96,)),xy*2-1],-1)
            else:
                _,f,p,d=map(torch.cat,zip(*(data[i] for i in range(start,start+len(a)))))
                f=f.cuda()
                p=(p+d).cuda()
            v=b.permute(0,3,1,2).float().cuda()
            pooled.append(F.adaptive_avg_pool2d(v,(2,3)).flatten(2).transpose(1,2).half())
            local.append(F.grid_sample(v,f[:,:,None,-4:-2],align_corners=False).squeeze(-1).transpose(1,2).half())
            feats.append(f)
            prior.append(p)
            start+=len(a)
    f,p,q,l=map(torch.cat,(feats,prior,pooled,local))
    ann=semantic(split)
    labels=values((f[:,:,-4:]+1)/2,ann)
    hand=(ann[:,:,4]*(ann[:,:,1]-ann[:,:,3]).abs()).sum(1)>.10
    allow=gestures(f)&(p>-100)
    ids=torch.arange(len(rows),device='cuda')
    prev=predecessor(rows)
    seq=[ids]
    for _ in range(4):seq.append(prev[seq[-1]].masked_fill(seq[-1]<0,-1))
    seq=torch.stack(seq,1)
    if split=='train':
        y=(labels[:,:,2]*.75+labels[:,:,3]*.25)*allow
        ix=ids[hand&(y.sum(1)>0)&(allow.sum(1)>1)]
        y=y/y.sum(1,keepdim=True).clamp_min(1.e-6)
    else:
        ix=ids
        y=None
    print(split,'rows',len(rows),'used',len(ix),flush=True)
    return dict(f=f,l=l,q=q,p=p,seq=seq,ix=ix,hand=hand,allow=allow,y=y,labels=labels)

def forward(net,z,idx,past):
    seq=z['seq'][idx,:5 if past else 1]
    mask=seq<0
    return net(z['f'][idx],z['l'][idx],z['q'][seq.clamp_min(0)],mask)

@torch.no_grad()
def evaluate(net,z,past,amounts):
    net.eval()
    scores=torch.cat([forward(net,z,i,past) for i in z['ix'].split(128)])
    p=z['p']
    label=z['labels']
    a=z['ix']
    top=p.argmax(1)
    original=label[a,top]
    result=[]
    for w in amounts:
        idx=(p+w*scores).masked_fill(~z['allow'],-1e6).argmax(1)
        idx=torch.where(z['allow'][a,top],idx,top)
        cur=label[a,idx]
        hand=z['hand']
        result.append(dict(w=w,correct=int(cur[hand,2].sum()),valid=int(cur[hand,0].sum()),
            changed=int(((top!=idx)&hand).sum()),fixed=int((cur[hand,2]>original[hand,2]).sum()),
            harmed=int((cur[hand,2]<original[hand,2]).sum()),outside=int(((top!=idx)&~hand).sum())))
    return result

def run():
    torch.set_num_threads(2)
    start=time.monotonic()
    tr=inputs('train')
    val=inputs('val')
    report={'baseline_val':None,'models':{}}
    for past in [False,True]:
        torch.manual_seed(271)
        net=Context().cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.02)
        best=None
        log=[]
        for epoch in range(1,9):
            if epoch==7:opt.param_groups[0]['lr']=.0003
            net.train()
            for i in tr['ix'][torch.randperm(len(tr['ix']),device='cuda')].split(96):
                logits=forward(net,tr,i,past).masked_fill(~tr['allow'][i],-1e4)
                loss=F.cross_entropy(logits,tr['y'][i])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            base,*candidates=evaluate(net,val,past,[0,.25,.5,1.,2.,4.])
            report['baseline_val']=base
            log.append(candidates)
            for item in candidates:
                key=(item['correct']+2*(item['valid']-base['valid'])-item['outside'],-item['changed'])
                if best is None or key>best[0]:
                    best=(key,epoch,item,copy.deepcopy(net.state_dict()))
        key,epoch,selected,weights=best
        name='history' if past else 'current'
        torch.save(weights,ROOT/(name+'.pt'))
        report['models'][name]=dict(epoch=epoch,val=selected,log=log)
        print(name,epoch,selected,flush=True)
    test=inputs('test')
    for name,obj in report['models'].items():
        net.load_state_dict(torch.load(ROOT/(name+'.pt'),weights_only=True))
        base,item=evaluate(net,test,name=='history',[0,obj['val']['w']])
        report['baseline_test']=base
        obj['test']=item
        print(name,item,flush=True)
        if name=='history':
            obj['no_history']=evaluate(net,test,False,[obj['val']['w']])[0]
            print('history ablated',obj['no_history'],flush=True)
    report['seconds']=time.monotonic()-start
    (ROOT/'context.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':run()
