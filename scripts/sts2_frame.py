"""Lossless online screenshots. The actor receives pixels only, never a game receipt."""
import mmap
import os
from pathlib import Path
import re
import struct
from PIL import Image

SIZE=(1920,1080)
LENGTH=8+SIZE[0]*SIZE[1]*3
MAGIC=0x564C4131


def open_frame(path):
    if not isinstance(path,Path) or path.suffix!='.rgb':
        return Image.open(path)
    token=path.parent.name
    if not re.fullmatch('[a-f0-9]{32}',token) or not re.fullmatch('[0-9]{7}',path.stem):
        raise ValueError('Bad screenshot identifier')
    seq=int(path.stem)
    if os.name!='nt':raise FileNotFoundError(path)
    # The plugin publishes the receipt only after closing its writable view.
    # Copy before releasing the handle. Never reuse a different sequence.
    with mmap.mmap(-1,LENGTH,tagname=f'SpireVLA-{token}-{seq}',access=mmap.ACCESS_READ) as view:
        if struct.unpack_from('<II',view)!=(MAGIC,seq):raise FileNotFoundError(path)
        return Image.frombytes('RGB',SIZE,view[8:])


class FrameChannel:
    def __init__(self):
        self.enabled=os.name=='nt' and os.environ.get('STS2_PNG')!='1'
        self.checked=self.shared=self.mismatch=0

    def request(self):
        if not self.enabled:return 0
        # Validate the initial three frames and periodically cross-check a later one.
        return 1 if self.checked<3 or (self.shared+1)%64==0 else 2

    def receive(self,path,env):
        png=path.with_suffix('.png')
        if not env.get('shared'):return png
        rgb=path.with_suffix('.rgb')
        if self.request()==1:
            try:
                with open_frame(rgb) as a,Image.open(png) as b:
                    same=a.size==b.size and a.tobytes()==b.convert('RGB').tobytes()
            except OSError:
                same=False
            if not same:
                self.enabled=False
                self.mismatch+=1
                return png
            self.checked+=1
        self.shared+=1
        return rgb
