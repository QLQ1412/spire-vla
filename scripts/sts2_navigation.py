"""Bounded UI navigation. Helpers never carry a policy decision id."""
import collections

def unique(keys, prefix):
    hits=[k for k in keys if k.startswith(prefix)]
    return hits[0] if len(hits)==1 else None

def slots(lines):
    holders=[]
    occupied=set()
    for line in lines[1:]:
        key,x,y=line.split()
        if key.startswith('NPotionHolder:'):holders.append((key,int(x),int(y)))
        if key.startswith('NPotion:'):occupied.add((int(x),int(y)))
    return [(k,any(abs(x-a)<10 and abs(y-b)<10 for a,b in occupied))
            for k,x,y in sorted(holders,key=lambda t:t[1])]

def shop_hit(keys, sections, index):
    # The named container center misses the item. Use its own child hitbox.
    groups={'CHARACTER_CARD':'NMerchantCard:', 'COLORLESS_CARD':'NMerchantCard:',
            'RELIC':'NMerchantRelic:', 'POTION':'NMerchantPotion:'}
    section=sections[index]
    if section not in groups:return
    prefix=groups[section]
    rank=sections[:index].count(section)
    if section.endswith('_CARD'):
        rank+=sections.count('CHARACTER_CARD') if section=='COLORLESS_CARD' else 0
    containers=[i for i,k in enumerate(keys) if k.startswith(prefix)]
    if len(containers)!=sum(groups.get(s)==prefix for s in sections):return
    start=containers[rank]+1
    end=next((i for i in range(start,len(keys)) if keys[i].startswith(('NMerchant','NBackButton:'))),len(keys))
    return unique(keys[start:end],'NClickableControl:Hitbox')

class Navigation:
    def __init__(self):
        self.room=None
        self.tries=collections.Counter()
        self.leaving=False
        self.discard=None
        self.potion=None
        self.target=None
        self.rest=None
        self.selected=False

    def arm_potion(self,lines,policy):
        room=tuple(lines[0].split()[1:3])
        if room!=self.room:
            self.__init__()
            self.room=room
        holder,*target=policy.split()
        self.potion=(holder,target,lines[0].split()[5])

    def choose(self,lines,policy,idle):
        state=lines[0].split()
        room=tuple(state[1:3])
        if room!=self.room:
            self.__init__()
            self.room=room
        keys=[s.split()[0] for s in lines[1:]]
        def get(prefix):return unique(keys,prefix)
        def allowed(k):return k and self.tries[k]<2
        if any(k.startswith('map:') for k in keys):return policy
        if self.target:
            enemy,holder,turn=self.target
            self.target=None
            if (turn==state[5] and enemy in keys and (holder,True) in slots(lines)
                    and not get('NPotionPopupButton:UseButton')):
                return enemy
        if self.potion:
            holder,target,turn=self.potion
            if policy==holder:return holder
            use=get('NPotionPopupButton:UseButton')
            if turn!=state[5] or (holder,True) not in slots(lines):
                self.potion=None
            elif use:
                self.potion=None
                if target and target[0] not in keys:return
                if target:self.target=(target[0],holder,turn)
                return use
            elif idle<2:return
            elif allowed(holder):return holder
            else:self.potion=None
        if state[2]=='RestSiteRoom':
            buttons=[k for k in keys if k.startswith('NRestSiteButton:')]
            cards=[k for k in keys if k.startswith('card:')]
            confirm=get('NConfirmButton:') or get('NCardSelectionConfirmButton:')
            if policy:
                if policy in buttons:self.rest=policy
                return policy
            if idle<3:return
            if confirm and self.selected and allowed(confirm):return confirm
            if cards:
                if not self.selected:
                    return next((c for c in cards if c in ('card:BASH','card:INFLAME')),cards[0])
                return
            go=get('NProceedButton:')
            if allowed(go):return go
            if self.rest in buttons and allowed(self.rest):return self.rest
            if idle>7 and self.rest and len(buttons)==2 and allowed(buttons[0]):return buttons[0]
        if state[2]=='TreasureRoom' and not policy and idle>=3:
            relic=get('NTreasureRoomRelicHolder:')
            if allowed(relic):return relic
            go=get('NProceedButton:')
            if allowed(go):return go
        if self.discard:
            slot=self.discard
            self.discard=None
            if (slot,True) in slots(lines) and get('NPotionPopupButton:DiscardButton'):
                return get('NPotionPopupButton:DiscardButton')
        if state[2]=='MerchantRoom':
            back=get('NBackButton:')
            merchant=get('NMerchantButton:')
            if back:
                self.leaving=True
                if policy and policy.startswith('NClickableControl:Hitbox') and not self.tries[policy]:
                    return policy
                if (policy or idle>=7) and allowed(back):return back
                return
            if merchant:
                if idle<1:return
                if not self.leaving and allowed(merchant):return merchant
                if self.leaving or idle>=5:
                    go=get('NProceedButton:')
                    if allowed(go):return go
                return
        rewards=[k for k in keys if k.startswith('reward:')]
        if not rewards:return policy
        if policy and policy.startswith('NPotionHolder:') and allowed(policy):
            self.discard=policy
            return policy
        if policy and not policy.startswith('reward:'):return policy
        if not policy and idle<1.5:return
        free=any(not full for _,full in slots(lines))
        options=[get('reward:GoldReward'),get('reward:RelicReward')]
        if free:options.append(get('reward:PotionReward'))
        options.append(get('reward:CardReward'))
        for item in options:
            if allowed(item):return item
        go=get('NProceedButton:')
        if idle>=5 and allowed(go):return go

    def record(self,key):
        self.tries[key]+=1
        if key.startswith('card:'):self.selected=True
