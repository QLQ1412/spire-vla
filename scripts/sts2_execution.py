"""Translate a decoded decision into game controls and submit one request."""
import json,time
from sts2_decision import Decision,decode,Table,G,OptionKind,vocab
from sts2_navigation import shop_hit,slots
from sts2_mouse_queue import atomic

def ordered_foe(frame,index,keys):
    """Disambiguate equal HP only if all living enemies match in position order."""
    table=frame.table(Table.CREATURES)
    if not 0<=index<len(table):return
    target=table[index]
    if target[0]!=3 or not target[8] or not target[9]:return
    active=[row for row in table if row[0]==3 and row[8]]
    visible=[k for k in keys if k.startswith('enemy:')]
    if len(active)!=len(visible) or len(set(visible))!=len(visible):return
    for pos,(row,key) in enumerate(zip(active,visible,strict=True)):
        if int(row[2])!=pos or not key.endswith(f":{vocab.name('monster',int(row[3]))}:{int(row[4])}"):
            return
    pos=int(target[2])
    if 0<=pos<len(visible):return visible[pos]

def needs_shop_scroll(decision,lines):
    state=lines[0].split()
    if (decision.verb!='SELECT_CARD' or decision.action[2]!=Table.CARDS or
            state[2]!='MerchantRoom' or int(state[1])!=decision.floor):return False
    keys=[s.split()[0] for s in lines[1:]]
    return (sum(k.startswith('card:') for k in keys)>=5 and
            any(k.startswith('NConfirmButton:') for k in keys) and resolve(decision,lines) is None)

def resolve(x,lines):
    decision=x if isinstance(x,Decision) else decode(x)
    f,a,verb,floor=decision.frame,decision.action,decision.verb,decision.floor
    keys=[l.split()[0] for l in lines[1:]]
    state=lines[0].split()
    if floor!=int(state[1]): return
    def match(prefix):
        found=[k for k in keys if k.startswith(prefix)]
        if len(found)==1:return found[0]
    if verb=='TRAVEL':
        r,c=f.table(Table.MAP_NODES)[a[3],:2]
        return match(f'map:{c},{r}')
    if verb=='END_TURN' and int(state[5])==f.gvals[G.COMBAT_ROUND]:
        return match('NEndTurnButton:')
    if verb=='PLAY_CARD' and int(state[5])==f.gvals[G.COMBAT_ROUND]:
        cards=f.table(Table.CARDS)
        hand=[f"hand:{c[2]}:{vocab.name('card',int(c[4]))}" for c in cards if c[0]==1]
        if sorted(hand)!=sorted(k for k in keys if k.startswith('hand:')):return
        c=cards[a[3]]
        start=f"hand:{c[2]}:{vocab.name('card',int(c[4]))}"
        dest='playzone'
        if a[4]>=0:
            foe=f.table(Table.CREATURES)[a[4]]
            monster=vocab.name('monster',int(foe[3]))
            hp=int(foe[4])
            suffix=f":{monster}:{hp}"
            found=[k for k in keys if k.startswith('enemy:') and k.endswith(suffix)]
            if monster=='WATERFALL_GIANT' and hp==-1 and int(foe[5])==-1:
                found=[k for k in keys if k.startswith('enemy:') and k.split(':')[2]==monster
                       and int(k.split(':')[3])>900000000]
            if not found:return
            dest=found[0] if len(found)==1 else ordered_foe(f,int(a[4]),keys)
            if dest not in found:return
        if start in keys and dest in keys:return start+' '+dest
    if verb=='USE_POTION' and a[2]==Table.POTIONS and int(state[5])==f.gvals[G.COMBAT_ROUND]:
        row=f.table(Table.POTIONS)[a[3]]
        idx=int(row[2])
        holders=slots(lines)
        if not 0<=idx<len(holders) or not holders[idx][1]:return
        if 'potions=' in lines[0] and lines[0].split('potions=')[1].split(',')[idx]!=vocab.name('potion',int(row[3])):return
        if a[4]>=0:
            target=f.table(Table.CREATURES)[a[4]]
            if target[0]==3:
                suffix=f":{vocab.name('monster',int(target[3]))}:{target[4]}"
                foes=[k for k in keys if k.startswith('enemy:') and k.endswith(suffix)]
                if not foes:return
                dest=foes[0] if len(foes)==1 else ordered_foe(f,int(a[4]),keys)
                if dest not in foes:return
                return holders[idx][0]+' '+dest
        return holders[idx][0]
    if verb=='SELECT_CARD' and a[2]==Table.CARDS:
        name=vocab.name('card',int(f.table(Table.CARDS)[a[3],4]))
        visible=[s.split() for s in lines[1:] if s.startswith('card:')]
        in_combat=any(k.startswith('hand:') for k in keys)
        if in_combat:
            hand_y=min(int(s.split()[2]) for s in lines[1:] if s.startswith('hand:'))
            visible=[s for s in visible if int(s[2])<hand_y*.9]
        matches=[s[0] for s in visible if s[0]=='card:'+name or
                 (s[0].startswith('card:'+name+'_') and s[0][len(name)+6:].isdigit())]
        if matches:return matches[0]
    if verb=='CONFIRM_SELECTION':return match('NConfirmButton:') or match('NCardSelectionConfirmButton:')
    if verb=='DISCARD_POTION' and a[2]==Table.POTIONS:
        idx=int(f.table(Table.POTIONS)[a[3],2])
        holders=slots(lines)
        if 0<=idx<len(holders) and holders[idx][1]:return holders[idx][0]
    if verb=='PROCEED':return match('event:PROCEED') or match('NProceedButton:')
    if verb=='OPEN_CHEST':return match('NTreasureButton:')
    if verb=='SKIP':return match('NCardRewardAlternativeButton:')
    if verb=='PICK_OFFER_CARD' and a[2]==Table.CARDS:
        return match('card:'+vocab.name('card',int(f.table(Table.CARDS)[a[3],4])))
    if verb=='CHOOSE_OPTION' and a[2]==Table.OPTIONS:
        opt=f.table(Table.OPTIONS)[a[3]]
        kind=OptionKind(opt[0])
        if kind==OptionKind.CARD_REWARD_ALT and vocab.name('card_reward_alt',int(opt[3]))=='SKIP':
            return match('NCardRewardAlternativeButton:')
        if kind==OptionKind.TREASURE_RELIC and state[2]=='TreasureRoom':
            return match('NTreasureRoomRelicHolder:')
        if kind==OptionKind.REWARD_ITEM:
            reward=vocab.name('enum:RewardType',int(opt[3]))
            return match('reward:'+reward+'Reward')
        if kind==OptionKind.SHOP_ENTRY and state[2]=='MerchantRoom':
            rows=f.table(Table.OPTIONS)
            if not all(r[0]==OptionKind.SHOP_ENTRY for r in rows):return
            if not 0<=opt[5]<=int(state[4]):return
            sections=[vocab.name('shop_section',int(r[3])) for r in rows]
            return shop_hit(keys,sections,int(a[3]))
        prefix={OptionKind.REST_OPTION:'NRestSiteButton:',OptionKind.EVENT_OPTION:'event:'}.get(kind)
        if prefix:
            choices=[k for k in keys if k.startswith(prefix)]
            if 0<=opt[2]<len(choices):return choices[opt[2]]


def submit(folder,decision,command,source,floor):
    helper=source!='teacher_mouse'
    stamp=str(time.time_ns()) if helper else decision.stem
    root=folder/stamp
    if not helper and (not decision.is_file() or root.with_suffix('.cmd').exists()):
        return False
    if helper:atomic(root.with_suffix('.helper'),command)
    if source=='control_recovery':atomic(root.with_suffix('.internal'),str(floor))
    atomic(root.with_suffix('.execution'),json.dumps(dict(source=source,command=command,
           floor=floor,decision=decision.stem if decision else None,submitted_ns=time.time_ns())))
    tmp=folder/'pending'
    tmp.write_text(stamp+' '+command)
    tmp.rename(folder/'request')
    print(folder.name,source,stamp,command,flush=True)
    for _ in range(100):
        if root.with_suffix('.ack').exists():return True
        if root.with_suffix('.reject').exists():return False
        time.sleep(.15)
    print('no execution receipt',folder.name,stamp,flush=True)
    return False
