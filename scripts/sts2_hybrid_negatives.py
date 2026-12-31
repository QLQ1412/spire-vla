"""Hold architecture and policy fixed, vary only training-pair construction."""
from sts2_hybrid import setup,fit,load,LAB,torch,sha,verify,write,save,diagnostics
from sts2_hybrid_audit import audit
if __name__=='__main__':
    setup()
    fit(hard_negatives=True)
    model=load(LAB/'context.hybrid.pt')
    model.special.load_state_dict(torch.load(LAB/'specialist-neg.pt',weights_only=True,map_location='cpu'))
    dest=LAB/'contrast.hybrid.pt'
    save(dest,model)
    report=dict(sha=sha(dest))
    for part in ['val','test']:
        report[part]=verify(model,part)
        print(part,report[part],flush=True)
    torch.cuda.empty_cache()
    report['diagnostics']=diagnostics(model)
    write(LAB/'contrast.json',report)
    del model
    torch.cuda.empty_cache()
    audit('contrast')
