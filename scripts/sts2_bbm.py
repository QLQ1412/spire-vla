"""Screenshot-derived guidance. No game or label readers."""
import time
import torch
from torch.nn import functional as F
from sts2_frame import open_frame

def gestures(f):
    xy=(f[..., -4:]+1)/2
    return (xy[...,1]>.67)&(xy[...,1]-xy[...,3]>.2)&(xy[...,3]>.12)

def directed(f):
    xy=(f[..., -2:]+1)/2
    return ((xy-xy.new_tensor([.48,.45]))*xy.new_tensor([1920,1080])).norm(dim=-1)>88

class Planner:
    """One constrained next-token vote, refreshed after at most three decisions."""
    def __init__(self):
        from transformers import AutoProcessor,AutoModelForImageTextToText
        from sts2_spatial_cache import MODEL,read_rgb
        self.read_rgb=read_rgb
        self.proc=AutoProcessor.from_pretrained(MODEL,local_files_only=True)
        self.model=AutoModelForImageTextToText.from_pretrained(MODEL,local_files_only=True,
            dtype=torch.bfloat16,attn_implementation='sdpa').eval().to('cuda')
        prompt=('You are playing Slay the Spire 2. Inspect the enemy intents, health, armor, energy and hand. '
                'Choose the priority for the next few cards. A: target an enemy for damage. '
                'B: use a non-targeted card for defense, buffs or area effects. '
                'C: unclear, mixed, or outside combat. Answer one letter only.')
        self.text=self.proc.apply_chat_template([dict(role='user',content=[
            dict(type='image'),dict(type='text',text=prompt)])],add_generation_prompt=True,
            tokenize=False,enable_thinking=False)
        ids=[self.proc.tokenizer.encode(a,add_special_tokens=False) for a in 'ABC']
        if not all(len(i)==1 for i in ids):raise ValueError(ids)
        self.ids=[i[0] for i in ids]
        self.ms=[]
        self.reset()
    def reset(self):
        self.anchor=None
        self.age=0
        self.vote=None
        self.bridged=False
    @torch.inference_mode()
    def ask(self,path):
        start=time.perf_counter()
        with open_frame(path) as im:image=self.read_rgb(im)
        batch=self.proc(text=[self.text],images=[image],return_tensors='pt').to('cuda')
        logits=self.model(**batch,use_cache=False,logits_to_keep=1).logits[0,-1].float()
        sub=logits[self.ids]
        vote=(sub.softmax(0)*(sub.logsumexp(0)-logits.logsumexp(0)).exp().mul(4).clamp(max=1)).cpu()
        self.ms.append(1000*(time.perf_counter()-start))
        return vote
    def __call__(self,path,h,f,prior,score,scene=None):
        mask=gestures(f)&(prior>-100)
        zero=torch.zeros_like(prior)
        if self.anchor is not None:
            if scene is None:
                expired=self.age>=3 or F.cosine_similarity(h,self.anchor).item()<.92
            else:
                expired=self.age>=7 or (scene-self.anchor).abs().mean().item()>12
            if expired:self.reset()
        if not mask[0,score.argmax()]:
            # A single click between hands can be an end-turn. Never bias it.
            if scene is not None and self.anchor is not None and not self.bridged:
                self.bridged=True
                self.age+=1
            else:self.reset()
            return zero
        target=directed(f)
        close=mask & (score>=score.max()-.8)
        if not ((close&target).any() and (close&~target).any()):
            if self.anchor is not None:self.age+=1
            return zero
        if self.anchor is None:
            self.vote=self.ask(path)
            self.anchor=(scene if scene is not None else h).clone()
        a,b,c=self.vote.tolist()
        bias=.36*(a-b)*((.85 if scene is not None else .70)**self.age)
        self.age+=1
        return bias*(target.float()*2-1)*close

class Episodes:
    """A bounded store of paired decisions from the first fork of comparable runs."""
    capacity=512
    def __init__(self,store=None):
        self.store=store
        self.cache=None
    def __len__(self):return len(self.store[0]) if self.store else 0
    def add(self,pairs):
        if not pairs:return 0
        new=[torch.stack(t).detach().float().cpu() for t in zip(*pairs)]
        if not all(x.isfinite().all() for x in new):raise ValueError('Nonfinite memory')
        if self.store:new=[torch.cat([x,y]) for x,y in zip(self.store,new)]
        self.store=[x[-self.capacity:].clone() for x in new]
        self.cache=None
        return len(pairs)
    @torch.no_grad()
    def learn(self,groups,scores):
        if len(groups)!=len(scores) or not all(groups):return 0
        spread=max(scores)-min(scores)
        if spread<1:return 0
        pairs=[]
        for i,x in enumerate(groups):
            for j,y in enumerate(groups):
                diff=scores[i]-scores[j]
                if diff<max(1,.25*spread):continue
                for a,b in zip(x,y):
                    ha,fa,_,_,ia=a
                    hb,fb,_,_,ib=b
                    if F.cosine_similarity(ha,hb).item()<.98:break
                    pos,neg=fa[0,ia.item()],fb[0,ib.item()]
                    distance=((pos[-4:]-neg[-4:]).reshape(2,2)*pos.new_tensor([960,540])).norm(dim=-1).max()
                    if distance<50:continue
                    if gestures(pos) and gestures(neg):
                        pairs.append((F.normalize(ha+hb)[0],pos,neg,torch.tensor(diff/spread)))
                    break
        return self.add(pairs)
    @torch.no_grad()
    def query(self,h,f,p):
        zero=torch.zeros_like(p)
        valid=gestures(f)[0]&(p[0]>-100)
        if not len(self) or valid.sum()<2:return zero
        if self.cache is None or self.cache[0].device!=h.device:
            self.cache=[x.to(h.device) for x in self.store]
        keys,pos,neg,strength=self.cache
        similarity,idx=(keys@F.normalize(h)[0]).topk(min(len(self),12))
        def match(entries):
            z=entries[idx]
            sim=F.normalize(z[:,:96])@F.normalize(f[0,:,:96]).T
            delta=(z[:,None,-4:]-f[0,None,:,-4:]).reshape(len(idx),-1,2,2)
            dist=(delta*z.new_tensor([960,540])).norm(dim=-1).amax(-1)
            return (sim-.0005*dist).masked_fill(~valid|(dist>100),-2).max(1)
        a,i=match(pos)
        b,j=match(neg)
        ok=(similarity>.96)&(a>.86)&(b>.86)&(i!=j)
        weights=(40*similarity+15*(a+b)).masked_fill(~ok,-1e4).softmax(0)*ok*strength[idx]
        # Both alternatives must still exist. Opposite evidence cancels.
        return .35*(zero.scatter_add(1,i[None],weights[None])-zero.scatter_add(1,j[None],weights[None]))

class Advisor:
    def __init__(self,memory,planner=None,shadow=True):
        self.memory=memory
        self.planner=planner
        self.shadow=shadow
        self.counts=dict(frames=0,hits=0,changes=0)
    def reset(self):
        if self.planner is not None:self.planner.reset()
    def __call__(self,path,h,f,p,d,scene=None):
        score=p+d
        bias=self.memory.query(h,f,p)
        if self.planner is not None:bias=bias+self.planner(path,h,f,p,score,scene)
        bias=bias.clamp(-.45,.45)
        # No switches to or from clicks or filtered proposals.
        if not gestures(f)[0,score.argmax()]:bias=torch.zeros_like(p)
        changed=(score+bias).argmax()
        if not gestures(f)[0,changed]:bias=torch.zeros_like(p)
        self.counts['frames']+=1
        self.counts['hits']+=int(bool(bias.any()))
        self.counts['changes']+=int(bool((score+bias).argmax()!=score.argmax()))
        return p if self.shadow else p+bias
