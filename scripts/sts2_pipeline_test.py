"""Windows regression tests using disposable local split and receipt files."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import sts2_act1_pipeline as pipeline
import sts2_act1_split as split
from sts2_samples import require_mouse


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=Path(__file__).resolve().parents[1]/'outputs')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root/'out'
        self.out.mkdir()

    def test_freeze_no_newline_conversion(self):
        for final in [b'\r\n',b'\n']:
            payload = b'{"a":1}'+final+b'{"b":2}'+final
            for key in ['train','val']:
                (self.root/f'act1-{key}.jsonl').write_bytes(payload)
            with patch.multiple(pipeline,DATA=self.root,OUT=self.out),patch.object(split,'main'):
                pipeline.freeze()
            hashes = json.loads((self.out/'manifest.json').read_bytes())
            for key,digest in hashes.items():
                self.assertEqual(digest,hashlib.sha256(payload).hexdigest())
                self.assertEqual((self.out/f'act1-{key}.jsonl').read_bytes(),payload)

    def test_hash_failure_preserves_old_copy(self):
        name = 'act1-val.jsonl'
        (self.root/name).write_bytes(b'invalid')
        (self.out/name).write_bytes(b'original')
        with patch.multiple(pipeline,DATA=self.root,OUT=self.out),self.assertRaises(ValueError):
            pipeline.copy_split(name,hashlib.sha256(b'original').hexdigest())
        self.assertEqual((self.out/name).read_bytes(),b'original')

    def test_reserved_seed_rejected(self):
        (self.root/'session').mkdir()
        (self.root/'session'/'started').write_text('HELD')
        (self.root/'act1-flow.jsonl').write_text('{"image":"session/a.png"}')
        with patch.object(split,'DATA',self.root),patch.object(split,'reserved_seeds',return_value={'HELD'}):
            with self.assertRaisesRegex(ValueError,'Reserved'):
                split.main()

    def test_invalid_frame_rejected(self):
        file = self.root/'1.ack'
        file.with_suffix('.invalid-frame').write_text('stale map')
        with self.assertRaisesRegex(ValueError,'unusable screenshot'):
            require_mouse(file,None,[])


if __name__=='__main__':
    unittest.main()
