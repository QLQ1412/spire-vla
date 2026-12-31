"""Training-only privileged labels. Never read by the live policy."""
import hashlib,os
import numpy as np
import torch
from sts2_unified_cache import ROOT,DATA,read


def targets(device='cuda'):
    path=ROOT/'aux-v1.pt'
    rows=read('train')
    digest=hashlib.sha256((ROOT/'manifest.json').read_bytes()).hexdigest()
    if not path.exists():
        from sts2_distill import distributions
        n=len(rows)
        pts=np.zeros((n,10,2),dtype=np.float32)
        ids=np.full((n,10),-1,dtype=np.int64)
        probs=torch.zeros(n,10)
        vocab={}
        indices=[]
        for i,r in enumerate(rows):
            p=DATA/r['image']
            cmd=p.with_suffix('.cmd').read_text().split()[1:]
            if not cmd[0].startswith('hand:'):
                continue
            hand=[line.split() for line in p.with_suffix('.state').read_text().splitlines() if line.startswith('hand:')]
            for j,(name,x,y) in enumerate(hand):
                key=name.split(':')[-1]
                pts[i,j]=[int(x)/1920,int(y)/1080]
                ids[i,j]=vocab.setdefault(key,len(vocab))
            indices.append(i)
        assert len(vocab)<=256 and len(indices)>0
        probs[indices]=distributions([rows[i] for i in indices])
        assert torch.isfinite(probs).all() and not probs[ids<0].any()
        print(len(indices),'drags',len(vocab),'types',int((ids>=0).sum()),'instances')
        torch.save(dict(digest=digest,vocab=vocab,tensors=[torch.from_numpy(pts),torch.from_numpy(ids),probs]),path.with_suffix('.tmp'))
        os.replace(path.with_suffix('.tmp'),path)
    state=torch.load(path,map_location=device,weights_only=True)
    if state['digest']!=digest:
        raise ValueError('Stale auxiliary targets')
    return state['tensors']


if __name__=='__main__':
    targets('cpu')
