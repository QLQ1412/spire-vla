"""Decode the selected SpireNet action without accessing live game controls."""
import base64
from dataclasses import dataclass
from sts2_teacher_export import DATA,MOD,Vocab,parse_frame,Verb,Table,G,CreatureCol,CardCol
from spire.schema import OptionCol,OptionKind,Kind
vocab=Vocab.load(MOD/'spirenet'/'vocab.json')


@dataclass(frozen=True)
class Decision:
    frame: object
    action: object
    verb: str
    floor: int

def decode(payload):
    frame=parse_frame(base64.b64decode(payload['frame'],validate=True))
    index=int(payload['top_index'])
    if not 0<=index<len(frame.actions):raise ValueError('invalid teacher index')
    action=frame.actions[index]
    return Decision(frame,action,Verb(int(action[0])).name,int(frame.gvals[G.TOTAL_FLOOR]))
