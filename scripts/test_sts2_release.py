import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

import sts2_release as release
from sts2_cost_transfer import Residual
from sts2_transfer import centered,study


class ReleaseTests(unittest.TestCase):
    def test_archive_roundtrip_and_isolation(self):
        with tempfile.TemporaryDirectory(dir='.') as directory:
            root=Path(directory)
            manifest={}
            for i,split in enumerate(release.SPLITS):
                folder=root/split
                folder.mkdir()
                (folder/'started').write_text(f'test-seed-{i}')
                rows,meta=[],[]
                for j in range(3):
                    path=folder/f'{j}.png'
                    Image.new('RGB',(1920,1080),(i*60,j*45,90)).save(path)
                    path.with_suffix('.ack').touch()
                    path.with_suffix('.state').write_text('state 2')
                    if j==1:path.with_suffix('.helper').touch()
                    name=path.relative_to(root).as_posix()
                    rows.append(release.line(dict(image=name,action=[
                        [.5,.6,int(0<k<31),.04 if k else 0.] for k in range(32)])))
                    meta.append(release.line(dict(image=name,seed=f'test-seed-{i}',
                        floor=20 if j==2 else 2,sha256=release.digest(path.read_bytes()))))
                raw=''.join(rows).encode()
                (root/f'act1-{split}.jsonl').write_bytes(raw)
                (root/f'audit-{split}.jsonl').write_bytes(''.join(meta).encode())
                manifest[split]=hashlib.sha256(raw).hexdigest()
            (root/'manifest.json').write_text(json.dumps(manifest))
            with patch.multiple(release,DATA=root,FROZEN=root,OUT=root/'out'),patch('builtins.print'):
                release.build()
                dest=root/'out/actions-v1.zip'
                original=dest.read_bytes()
                release.build()
                self.assertEqual(original,dest.read_bytes())
                with zipfile.ZipFile(dest) as z:
                    self.assertEqual(sorted(z.namelist()),['manifest.json','test.jsonl','train.jsonl','val.jsonl'])
                    for split in release.SPLITS:
                        item=json.loads(z.read(split+'.jsonl'))
                        self.assertEqual(set(item),{'action','frame_sha256','kind','group'})
                        self.assertEqual(item['kind'],'click')
                (root/'act1-test.jsonl').write_bytes(b'')
                with self.assertRaises(ValueError):release.build()
                self.assertEqual(original,dest.read_bytes())

    def test_invalid_coordinates_and_button_sequences(self):
        for u in (-1,2,float('nan'),.4):
            with self.assertRaises(ValueError):
                release.gesture([[u,.5,0,.1 if i else 0] for i in range(32)])


class TransferTests(unittest.TestCase):
    def test_residual_degenerate_and_permutation_invariant(self):
        x=torch.eye(4)
        y=torch.ones(4,3)
        self.assertEqual(float(Residual(x[:1],y[:1])(x).abs().sum()),0.)
        self.assertTrue(torch.allclose(Residual(x,y)(x),Residual(x.flip(0),y.flip(0))(x)))

    def test_ranking_has_zero_conditional_mean(self):
        f=torch.zeros(1,3,100)
        f[0,:2,-4:]=torch.tensor([[0.,.8,0.,0.],[.2,.7,.1,0.]])
        p=torch.tensor([[.6,.1,.3]])
        x,valid=centered(f,p.log(),'geometry')
        self.assertEqual(valid.tolist(),[[True,True,False]])
        self.assertTrue(torch.allclose((x*p[...,None]).sum(1),torch.zeros(1,4),atol=1e-6))
        self.assertEqual(float(x[0,2].abs().sum()),0.)

    def test_selection_never_uses_held_rewards(self):
        f=torch.ones(1,2,100)
        f[0,1,:48]=-1
        f[0,:,-4:]=torch.tensor([[0.,.8,0.,0.],[.2,.7,.1,0.]])
        def row(i):return [None,f,None,torch.tensor([[.6,.4]]).log(),torch.tensor([i])]
        data={i:dict(seed=seed,branches=[row(0),row(1)],scores=[1,-1],greedy=[row(0)],
                     trials=[dict(reason='map_return')]*2) for i,seed in enumerate('abcd')}
        first=study(data)[-1]
        data[3]['scores'].reverse()
        last=study(data)[-1]
        self.assertEqual(first['train'],[[0],[1],[2]])
        self.assertEqual(first['selected'],last['selected'])
        self.assertEqual(first['validation_by_seed'],last['validation_by_seed'])
        self.assertNotEqual(first['alternatives']['geometry']['correct'],
                            last['alternatives']['geometry']['correct'])
