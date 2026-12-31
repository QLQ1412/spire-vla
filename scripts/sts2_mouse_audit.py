"""Validate input events, decision alignment and observable state transitions."""
from sts2_mouse_queue import atomic
from sts2_samples import boundaries,require_mouse
import csv,json,sys,collections
from pathlib import Path
from PIL import Image
from sts2_decision import DATA
from sts2_execution import resolve

def confirmed_draw(p,q,remaining,after,op):
    """Account for appended cards. Preserve all original receipt and recovery checks."""
    from sts2_decision import decode,Table,G,vocab
    from spire.schema import SeatCol,CardCol
    if q is None or not q.with_suffix('.decision').exists():return False
    current,following=[decode(json.loads(f.with_suffix('.decision').read_bytes())) for f in (p,q)]
    if current.verb!='PLAY_CARD' or current.floor!=following.floor:return False
    if current.frame.gvals[G.COMBAT_ROUND]!=following.frame.gvals[G.COMBAT_ROUND]:return False
    card=current.frame.table(Table.CARDS)[current.action[3]]
    if vocab.name('card',int(card[CardCol.CARD_ID]))!=op.split(':')[2]:return False
    before,post=[v.frame.table(Table.SEATS)[0] for v in (current,following)]
    if int(before[SeatCol.ENERGY])-int(post[SeatCol.ENERGY])!=int(card[CardCol.ENERGY_COST]):return False
    if len(remaining)+1!=before[SeatCol.HAND_COUNT] or len(after)!=post[SeatCol.HAND_COUNT]:return False
    if after[:len(remaining)]!=remaining:return False
    gained=len(after)-len(remaining)
    if gained<1:return False
    hand=[vocab.name('card',int(c[4])) for c in following.frame.table(Table.CARDS) if c[0]==1]
    if after!=hand:return False
    # Reject ambiguous shuffles or created cards. Confirm a matching decrease
    # in the draw pile and the departure of exactly one played card.
    removed=int(before[SeatCol.DRAW_COUNT])-int(post[SeatCol.DRAW_COUNT])
    left=sum(int(post[k])-int(before[k]) for k in (SeatCol.DISCARD_COUNT,SeatCol.EXHAUST_COUNT))
    return removed==gained and left==1


def validate(file,next_file,*,extended=False,spans=None,draws=False):
    require_mouse(file,next_file,boundaries(file.parent) if spans is None else spans)
    def read(suffix):return file.with_suffix(suffix).read_text().splitlines()
    before=read('.state')
    after=read('.after')
    cmd=read('.cmd')[0].split()[1:]
    keys={k:(int(x),int(y)) for k,x,y in map(str.split,before[1:])}
    stamp,w,h,x,y=map(float,read('.meta')[0].split())
    from sts2_samples import capture_path
    image=capture_path(file)
    with Image.open(image) as im:
        if im.size!=(w,h):raise ValueError('geometry')
        im.verify()
    def xy(x,y):
        if not (0<=x<w and 0<=y<h): raise ValueError('outside')
        return [x/w,y/h]
    pts=[[0,*xy(x,y),0,'start']]
    pressed=0
    for ts,kind,x,y,mask in csv.reader(read('.csv')):
        if kind=='down':pressed=1
        elif kind=='up':pressed=0
        if pressed!=int(mask) or int(ts)<stamp:raise ValueError('event order')
        pts.append([(int(ts)-stamp)/1000,*xy(float(x),float(y)),pressed,kind])
    if [p[-1] for p in pts[1:] if p[-1]!='move']!=['down','up']:raise ValueError('buttons')
    for key,event in [(cmd[0],'down'),(cmd[-1],'up')]:
        loc=next(p for p in pts if p[-1]==event)
        tx,ty=keys[key]
        if abs(tx-loc[1]*w)>2 or abs(ty-loc[2]*h)>2:raise ValueError('miss')
    decision=file.with_suffix('.decision')
    if not decision.exists():raise ValueError('navigation helper')
    if resolve(json.loads(decision.read_bytes()),before)!=' '.join(cmd):raise ValueError('teacher mismatch')
    if next_file:after=next_file.with_suffix('.state').read_text().splitlines()
    b,a=before[0].split(),after[0].split()
    def hand(lines):return [s.split()[0].split(':')[2] for s in lines if s.startswith('hand:')]
    op=cmd[0]
    if op.startswith('hand:'):
        left=hand(before)
        left.pop(int(op.split(':')[1]))
        ok=hand(after)==left and b[1]==a[1] and b[5]==a[5]
        if not ok and draws and b[1:3]==a[1:3] and b[5]==a[5]:
            ok=confirmed_draw(file,next_file,left,hand(after),op)
    elif op.startswith('NEndTurnButton'):ok=int(a[5])>int(b[5]) and a[1]==b[1]
    elif op.startswith('map:'):ok=int(a[1])==int(b[1])+1
    elif extended:
        from sts2_ui_check import confirmed
        ok=confirmed(op,before,after,json.loads(decision.read_bytes()))
    else:raise ValueError('unverified interface')
    if not ok:raise ValueError('unconfirmed result')
    return dict(image=image.name,viewport=[int(w),int(h)],events=pts,controls=cmd,
                provenance='synthetic_input_received_by_game',check='teacher_and_state_transition')

def export(d):
    spans=boundaries(d)
    files=sorted(d.glob('*.ack'),key=lambda f:float(f.with_suffix('.meta').read_text().split()[0]))
    reasons=collections.Counter()
    rows=[]
    for i,f in enumerate(files):
        try:rows.append(validate(f,files[i+1] if i+1<len(files) else None,spans=spans))
        except (ValueError,KeyError,IndexError,OSError) as e:reasons[str(e)]+=1
    report=dict(seed=(d/'started').read_text().strip(),recorded=len(files),accepted=len(rows),
                excluded=reasons,points=sum(len(x['events'])-1 for x in rows))
    atomic((d/'mouse.jsonl'),''.join(json.dumps(x)+'\n' for x in rows))
    atomic((d/'mouse-audit.json'),json.dumps(report,indent=2))
    from sts2_flow_data import package
    package(d)
    print(report)
if __name__=='__main__':
    export(DATA/sys.argv[1] if len(sys.argv)>1 else max(DATA.glob('teacher-6*')))
