"""Check policy-backed UI transitions using the next pre-action state."""
import base64
from collections import Counter
from sts2_decision import parse_frame, Table, Verb, vocab
from sts2_navigation import slots

def confirmed(op, before, after, decision):
    b,a=before[0].split(),after[0].split()
    if b[1:3]!=a[1:3]:return False
    pre={s.split()[0] for s in before[1:]}
    post={s.split()[0] for s in after[1:]}
    def has(prefix):return any(k.startswith(prefix) for k in post)
    def relics(keys):return {k for k in keys if k.startswith('NRelicInventoryHolder:')}
    def deck(state):
        return Counter(s.split('~')[0] for s in state.split(' deck=')[1].split()[0].split(','))
    frame=parse_frame(base64.b64decode(decision['frame']))
    action=frame.actions[decision['top_index']]
    verb=Verb(int(action[0]))
    if op.startswith('card:') and verb==Verb.SELECT_CARD:
        # Only a combat overlay disappearing in the same round counts.
        def overlay(lines):
            return {name for name,x,y in map(str.split,lines[1:]) if name.startswith('card:') and 160<int(y)<810}
        return (b[2]=='CombatRoom' and b[5]==a[5] and op in overlay(before)
                and not overlay(after) and has('enemy:') and has('hand:')
                and any(k.startswith('enemy:') for k in pre))
    if op.startswith('NClickableControl:Hitbox'):
        opt=frame.table(Table.OPTIONS)[action[3]]
        return b[2]=='MerchantRoom' and int(b[4])-int(a[4])==int(opt[5])>0
    if op.startswith('card:') and verb==Verb.PICK_OFFER_CARD:
        if not any(k.startswith('NCardRewardAlternativeButton:') for k in pre):return False
        if has('card:') or has('NCardRewardAlternativeButton:') or not has('NProceedButton:'):return False
        if ' deck=' in before[0]:
            return ' deck=' in after[0] and deck(after[0])-deck(before[0])==Counter([op[5:]])
        return True
    if op in ('event:PROCEED','NProceedButton:ProceedButton'):
        return verb==Verb.PROCEED and has('map:') and not any(k.startswith('map:') for k in pre)
    if op in post:return False
    if op.startswith('NCardRewardAlternativeButton:'):
        return (not has('card:') and has('NProceedButton:') and ' deck=' in before[0]
                and ' deck=' in after[0] and deck(before[0])==deck(after[0]))
    if op.startswith('event:'):
        opt=frame.table(Table.OPTIONS)[action[3]]
        return op[6:]==vocab.name('event_option_key',int(opt[3])) and (has('event:') or has('reward:') or has('map:'))
    if op=='reward:GoldReward':return int(a[4])>int(b[4])
    if op=='reward:CardReward':return has('card:') and has('NCardRewardAlternativeButton:')
    if op=='reward:PotionReward':return sum(v for _,v in slots(after))>sum(v for _,v in slots(before))
    if op=='reward:RelicReward' or op.startswith('NTreasureRoomRelicHolder:'):
        return bool(relics(post)-relics(pre))
    if op.startswith('NTreasureButton:'):return has('NTreasureRoomRelicHolder:')
    if op.startswith('NRestSiteButton:'):
        opt=frame.table(Table.OPTIONS)[action[3]]
        kind=vocab.name('rest_option',int(opt[3]))
        return (kind=='SMITH' and has('card:')) or (kind=='HEAL' and int(a[3])>int(b[3]))
    return False
