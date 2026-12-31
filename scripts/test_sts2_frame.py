import mmap
import os
from pathlib import Path
import struct
import tempfile
import unittest
import uuid
from PIL import Image
from sts2_frame import FrameChannel,LENGTH,SIZE,MAGIC,open_frame


class FrameTest(unittest.TestCase):
    def test_invalid_identifier(self):
        with self.assertRaises(ValueError):open_frame(Path('bad/0000001.rgb'))

    def test_legacy_png(self):
        channel=FrameChannel()
        self.assertEqual(channel.receive(Path('sample'),{}),Path('sample.png'))
        channel.enabled=True
        for n in (0,1,2):
            channel.checked=n
            self.assertEqual(channel.request(),1)
        channel.checked=3
        channel.shared=62
        self.assertEqual(channel.request(),2)
        channel.shared=63
        self.assertEqual(channel.request(),1)

    @unittest.skipUnless(os.name=='nt','Windows shared screenshots')
    def test_exact_pixels_and_stale_or_corrupt_frames(self):
        channel=FrameChannel()
        channel.enabled=True
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as root:
            token=uuid.uuid4().hex
            path=Path(root)/token/'0000019'
            path.parent.mkdir()
            with mmap.mmap(-1,LENGTH,tagname=f'SpireVLA-{token}-19') as buf:
                image=Image.new('RGB',SIZE,(80,92,153))
                image.save(path.with_suffix('.png'))
                buf.write(struct.pack('<II',MAGIC,19))
                buf.write(image.tobytes())
                self.assertEqual(channel.receive(path,dict(shared=True)),path.with_suffix('.rgb'))
                self.assertEqual(channel.checked,1)
                buf[9]=0
                self.assertEqual(channel.receive(path,dict(shared=True)),path.with_suffix('.png'))
                self.assertEqual(channel.request(),0)
                self.assertEqual(channel.mismatch,1)
                buf[4]=20
                with self.assertRaises(FileNotFoundError):open_frame(path.with_suffix('.rgb'))


if __name__=='__main__':unittest.main()
