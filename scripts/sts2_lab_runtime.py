"""Load a portable image-to-mouse policy without instantiating Qwen or a live teacher."""
from pathlib import Path
import torch
from PIL import Image
from sts2_lab import LAB,Tiny,sha,write,measure,data,read
from sts2_lab_rank import Judge,Policy
from sts2_lab_eval import Blend,locked,build_net,teacher
from sts2_unified_cache import small
from sts2_mouse_infer import steady_click

def load(path):
    bundle=torch.load(path,map_location='cpu',weights_only=True)
    if bundle['format']!='sts2-rgb-student-1':raise ValueError('Unknown bundle')
    net=Tiny(None)
    net.load_state_dict(bundle['model'],strict=True)
    if 'judge' in bundle:
        j=Judge().cuda()
        j.load_state_dict(bundle['judge'],strict=True)
        policy=Policy(net,j,bundle['amount'])
    else:policy=Blend([net],bundle['steps'])
    if 'risk' in bundle:
        from sts2_lab_affordance import Risk,VisualPolicy
        safety=Risk().cuda()
        safety.load_state_dict(bundle['risk'],strict=True)
        if 'change' in bundle:
            from sts2_lab_temporal import Change,StreamPolicy
            change=Change().cuda()
            change.load_state_dict(bundle['change'],strict=True)
            policy=StreamPolicy(policy,safety,change)
            if 'adapter' in bundle:
                from sts2_lab_residual import Residual
                policy.adapter=Residual().cuda()
                policy.adapter.load_state_dict(bundle['adapter'],strict=True)
        else:policy=VisualPolicy(policy,safety)
    return policy.eval().requires_grad_(False)

def predictor(path):
    model=load(path)
    @torch.inference_mode()
    def predict(image):
        with Image.open(image) as im:x=torch.from_numpy(small(im))[None].cuda()
        return steady_click(model.sample(x,None)[0].cpu().numpy())
    if hasattr(model,'reset'):predict.reset=model.reset
    predict.weights=sha(path)
    return predict

def pack():
    from sts2_lab import setup
    setup()
    info=locked()
    report={}
    base=teacher()
    v=data('val')
    for name,key in [('fast',info['winner']),('rank','kd-42-rank')]:
        model=build_net(base,key)
        bundle=dict(format='sts2-rgb-student-1',key=key)
        if isinstance(model,Policy):
            bundle.update(model=model.net.state_dict(),judge=model.judge.state_dict(),amount=model.amount)
        else:
            assert len(model.members)==1
            bundle.update(model=model.members[0].state_dict(),steps=model.steps)
        p=LAB/(name+'.student.pt')
        tmp=p.with_suffix('.tmp')
        torch.save(bundle,tmp)
        standalone=load(tmp)
        stats,pred=measure(standalone,v)
        assert stats['hit']==info['val'][key]['hit'] and not stats['rejected']
        with torch.no_grad():
            y=standalone.sample(v[0][:8],None)
            assert torch.equal(y,model.sample(v[0][:8],v[1][:8]))
        tmp.replace(p)
        report[name]=dict(key=key,sha=sha(p),params=sum(a.numel() for a in standalone.parameters()),
                          bytes=p.stat().st_size,val=stats)
        print(name,report[name],flush=True)
    write(LAB/'bundles.json',report)

if __name__=='__main__':pack()
