"""Independent exporter and data provenance checks for ReplayProbe runs."""
import json
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import get_context

def capture_path(file):
    return file.with_suffix('.jpg' if (file.parent/'compact').is_file() else '.png')

def boundaries(folder):
    # File times share one clock. Game ticks and teacher ids use different clocks.
    spans=[]
    for marker in folder.glob('*.recovering'):
        end=marker.with_suffix('.recovery')
        spans.append((marker.stat().st_mtime_ns,
                      end.stat().st_mtime_ns if end.exists() else float('inf')))
    return spans

def require_mouse(file,following,spans):
    if file.with_suffix('.invalid-frame').exists():
        raise ValueError('unusable screenshot')
    for suffix in ('.helper','.internal','.recovering','.recovery','.reject'):
        if file.with_suffix(suffix).exists():
            raise ValueError('navigation helper' if suffix=='.helper' else 'non-mouse action')
    receipt=file.with_suffix('.execution')
    protocol=file.parent/'protocol'
    if not receipt.exists() and protocol.is_file() and protocol.read_text().strip()=='mouse-v2':
        raise ValueError('missing execution record')
    if receipt.exists():
        event=json.loads(receipt.read_bytes())
        if (event['source']!='teacher_mouse' or event['decision']!=file.stem
                or event['command']!= ' '.join(file.with_suffix('.cmd').read_text().split()[1:])):
            raise ValueError('not a teacher mouse command')
    if not spans:return
    # Never attribute a recovered result to the preceding mouse attempt.
    start=min(file.with_suffix(s).stat().st_mtime_ns for s in ('.decision','.state'))
    end=following.with_suffix('.state') if following else file.with_suffix('.after')
    finish=max(end.stat().st_mtime_ns,file.stat().st_mtime_ns)
    for left,right in spans:
        if start<=right and left<=finish:raise ValueError('recovery transition')

def collect(folder):
    from sts2_mouse_audit import export
    from sts2_mouse_queue import checkpoint
    from sts2_reaudit import audit,batch
    for attempt in range(4):
        try:
            export(folder)
            audit(folder)
            checkpoint()
            if (folder/'ended').exists():batch(False)
            return
        except OSError:
            if attempt==3:raise
            time.sleep(.25)

class Collector:
    """Only pass directory names to the worker. Raw files survive a worker crash."""
    def __init__(self):
        self.pool=None
        self.jobs={}
    def submit(self,folder):
        final=(folder/'ended').exists()
        key=(folder,final)
        if key in self.jobs and not self.jobs[key].done():return
        if not self.pool:self.pool=ProcessPoolExecutor(1,mp_context=get_context('spawn'))
        try:
            task=self.pool.submit(collect,folder)
        except BrokenProcessPool:
            self.pool.shutdown(wait=False)
            self.pool=None
            print('export worker stopped, retrying',folder,flush=True)
            return self.submit(folder)
        self.jobs[key]=task
        def report(result):
            if result.exception():print('export failed',folder,repr(result.exception()),flush=True)
        task.add_done_callback(report)
    def close(self):
        if self.pool:self.pool.shutdown(wait=True)
