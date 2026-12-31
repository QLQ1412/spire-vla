"""One epoch of screenshot-conditioned rectified flow over mouse trajectories."""
import hashlib,json,math,os,random,sys,time
from pathlib import Path
import torch
from torch import nn
from PIL import Image
from peft import LoraConfig,get_peft_model,get_peft_model_state_dict,set_peft_model_state_dict
from transformers import AutoProcessor,AutoModelForImageTextToText
from sts2_mouse_queue import DATA,atomic

ROOT=DATA.parents[1]
MODEL=ROOT/'models/Qwen3.5-2B'
OUT=ROOT/'outputs/sts2-act1-epoch1'
CFG=dict(width=576,height=320,steps=32,head=256,rank=8,seed=42,accum=8)
class Flow(nn.Module):
    def __init__(self,hidden):
        super().__init__()
        h=CFG['head']
        self.visual=nn.Sequential(nn.LayerNorm(hidden),nn.Linear(hidden,h))
        self.input=nn.Linear(4,h)
        self.pos=nn.Parameter(torch.randn(1,32,h)*.02)
        self.time=nn.Sequential(nn.Linear(32,h),nn.SiLU(),nn.Linear(h,h))
        self.layers=nn.ModuleList([nn.TransformerDecoderLayer(h,8,4*h,dropout=0,batch_first=True,norm_first=True) for _ in range(3)])
        self.output=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,4))
    def forward(self,x,t,features):
        freq=torch.arange(1,17,device=x.device)*math.pi
        phase=t*freq
        h=self.input(x)+self.pos+self.time(torch.cat([phase.sin(),phase.cos()],-1))
        memory=self.visual(features.float())
        for layer in self.layers:h=layer(h,memory)
        return self.output(h)

def read(split,smoke):
    data=((DATA if smoke else OUT)/f'act1-{split}.jsonl').read_bytes()
    if not smoke and hashlib.sha256(data).hexdigest()!=json.loads((OUT/'manifest.json').read_bytes())[split]:
        raise ValueError('frozen split changed')
    return list(map(json.loads,data.splitlines()))

def main():
    smoke='--smoke' in sys.argv
    seed=CFG['seed']
    torch.manual_seed(seed)
    train,val=read('train',smoke),read('val',smoke)
    random.Random(seed).shuffle(train)
    if not smoke:
        if len(train)<10000:raise RuntimeError('insufficient examples')
        OUT.mkdir(parents=True,exist_ok=True)
        if (OUT/'done.json').exists():return
    processor=AutoProcessor.from_pretrained(MODEL,local_files_only=True)
    template=processor.apply_chat_template([dict(role='user',content=[dict(type='image')])],
                                          tokenize=False,add_generation_prompt=True)
    base=AutoModelForImageTextToText.from_pretrained(MODEL,local_files_only=True,dtype=torch.bfloat16,
              attn_implementation='sdpa').model
    model=get_peft_model(base,LoraConfig(r=8,lora_alpha=16,target_modules=r'.*language_model.*self_attn\.(q_proj|v_proj)')).cuda()
    base.language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.print_trainable_parameters()
    assert not any(p.requires_grad for p in base.visual.parameters())
    flow=Flow(base.config.text_config.hidden_size).cuda()
    adapter=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW([dict(params=adapter,lr=2e-5),dict(params=flow.parameters(),lr=2e-4)],weight_decay=.01)
    def loss(row):
        with Image.open(DATA/row['image']) as im:
            rgb=im.convert('RGB').resize((CFG['width'],CFG['height']),Image.Resampling.LANCZOS)
        batch=processor(text=[template],images=[rgb],return_tensors='pt').to('cuda')
        y=torch.tensor(row['action'],device='cuda',dtype=torch.float32)
        y=(y-y.new_tensor([.5,.5,.5,.03]))*y.new_tensor([2,2,2,30])
        y=y.unsqueeze(0)
        noise=torch.randn_like(y)
        t=torch.rand(1,1,1,device='cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16):
            feats=model(**batch,use_cache=False).last_hidden_state
            v=flow(noise.lerp(y,t),t,feats)
        return (v.float()-(y-noise)).square().mean()
    start=0
    ck=OUT/'latest.pt'
    if not smoke and ck.exists():
        state=torch.load(ck,map_location='cpu',weights_only=True)
        assert state['cfg']==CFG and state['length']==len(train)
        start=state['seen']
        set_peft_model_state_dict(model,state['adapter'])
        flow.load_state_dict(state['flow'])
        opt.load_state_dict(state['optimizer'])
        torch.cuda.set_rng_state(state['rng'])
    model.train()
    base.visual.eval()
    def save(n):
        blob=dict(cfg=CFG,seen=n,length=len(train),adapter=get_peft_model_state_dict(model),
                  flow=flow.state_dict(),optimizer=opt.state_dict(),rng=torch.cuda.get_rng_state())
        torch.save(blob,OUT/'latest.tmp')
        os.replace(OUT/'latest.tmp',ck)
    total=0
    clock=time.time()
    for i in range(start,len(train)):
        group=min(CFG['accum'],len(train)-i//CFG['accum']*CFG['accum'])
        value=loss(train[i])
        if not torch.isfinite(value):raise RuntimeError('nonfinite loss')
        (value/group).backward()
        total+=value.item()
        if smoke:
            for params in [adapter,list(flow.parameters())]:
                norm=torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True)
                assert norm.item()>0
                print('grad norm',norm.item())
            print('smoke',value.item(),'MiB',torch.cuda.max_memory_allocated()/2**20,flush=True)
            return
        n=i+1
        if n%CFG['accum']==0 or n==len(train):
            torch.nn.utils.clip_grad_norm_(adapter+list(flow.parameters()),1,error_if_nonfinite=True)
            opt.step()
            opt.zero_grad(set_to_none=True)
            if n%80==0 or n==len(train) or n==8:
                progress=dict(seen=n,epoch=1,length=len(train),mean_loss=total/(n-start),seconds=time.time()-clock)
                atomic(OUT/'progress.json',json.dumps(progress))
                print(progress,flush=True)
            if n%400==0 or n==len(train):save(n)
    model.eval()
    flow.eval()
    torch.manual_seed(seed)
    with torch.no_grad():
        score=sum(loss(row).item() for row in val)/len(val)
    if not math.isfinite(score):raise RuntimeError('validation failed')
    model.save_pretrained(OUT/'adapter',save_embedding_layers=False)
    torch.save(dict(cfg=CFG,model=flow.state_dict()),OUT/'flow.pt')
    atomic(OUT/'done.json',json.dumps(dict(epochs=1,train=len(train),validation=len(val),validation_flow_mse=score)))

if __name__=='__main__':main()
