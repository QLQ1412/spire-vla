"""Replay one source journal through visible controls. Fail closed on divergence."""
import sys,time
from sts2_whole import state,session,source,journal,fight,send
from sts2_whole_auto import click
from sts2_whole_export import export


def keys():
    return [s.split()[0] for s in state()[1:]]


def select(r):
    time.sleep(1)
    for card in r["cards"]:
        name="card:"+card["id"]
        candidates=[k for k in keys() if k==name or k.startswith(name+"_") and k[len(name)+1:].isdigit()]
        deck=[k for k in keys() if k.startswith("card:")]
        idx=card.get("option_index",-1)
        if 0<=idx<len(deck) and deck[idx] in candidates:
            click(deck[idx])
        elif len(candidates)==1:
            click(candidates[0])
        else:
            raise ValueError(("ambiguous selection",card,deck))
    for k in keys():
        if "ConfirmButton" in k and "Ftue" not in k:
            click(k)
            break


def special(r):
    if r["t"]=="pick":
        select(r)
        return
    held=[]
    for x in journal[:r["s"]]:
        if x["t"]=="potion_got":
            if None in held:
                held[held.index(None)]=x["id"]
            else:
                held.append(x["id"])
        if x["t"] in ("potion_used","potion_discard") and x["id"] in held:
            held[held.index(x["id"])]=None
    i=held.index(r["id"])
    click([k for k in keys() if k.startswith("NPotionHolder:")][i])
    click("NPotionPopupButton:UseButton")
    if r.get("target") not in (None,"IRONCLAD"):
        click(":"+r["target"]+":")


def rewards(rows):
    for x in rows:
        t=x["t"]
        if t=="gold" and "reward:GoldReward" in keys():
            click("reward:GoldReward")
        if t=="potion_got":
            click("reward:PotionReward")
        if t=="relic" and "reward:RelicReward" in keys():
            click("reward:RelicReward")
        if t=="acquire" and x["source"]=="reward":
            click("reward:CardReward")
            click("card:"+x["id"])
        if t=="outcome" and x["decision_type"]=="card_reward" and x["outcome"]=="skip":
            click("reward:CardReward")
            click("NCardRewardAlternativeButton")


def route():
    if source!=sys.argv[1] or list(session.glob("*.cmd")):
        raise RuntimeError("session not fresh")
    rooms=[x for x in journal if x["t"]=="room"]
    for room in rooms:
        floor=room["floor"]
        kind=room["kind"]
        print(floor,kind,room.get("id"))
        rows=[x for x in journal if x.get("floor")==floor]
        if floor>1:
            click("map:"+room["coord"])
            time.sleep(4)
        if kind=="event":
            for x in rows:
                if x["t"]=="outcome" and x["decision_type"]=="event":
                    click("event:"+x["option_id"])
                if x["t"]=="pick":
                    select(x)
            click("event:PROCEED")
            continue
        if kind=="combat":
            fight(floor,special=special)
            if room==rooms[-1]:
                break
            rewards(rows)
        elif kind=="merchant":
            purchases=[x for x in rows if x["t"]=="buy"]
            if purchases:
                click("NMerchantButton")
                time.sleep(1)
                slots=[k for k in keys() if k.startswith("NClickableControl:Hitbox")]
                if len(slots)!=14:
                    raise ValueError(("shop layout",slots))
                original={k:line.split()[1:] for line in state()[1:] if (k:=line.split()[0]) in slots}
                for buy in purchases:
                    i={"card":0,"relic":7,"potion":10,"removal_service":13}[buy["kind"]]+buy.get("slot",0)
                    x,y=map(int,original[slots[i]])
                    current=[s.split()[0] for s in state()[1:] if s.startswith("NClickableControl:Hitbox")
                             and abs(int(s.split()[1])-x)<40 and abs(int(s.split()[2])-y)<40]
                    if len(current)!=1:
                        raise ValueError(("shop slot",i,current))
                    click(current[0])
                    if buy["kind"]=="removal_service":
                        select(next(x for x in rows if x["t"]=="pick" and x["decision_id"]==buy["decision_id"]))
                        time.sleep(1)
                    if int(state()[0].split()[4])!=buy["gold_on_hand"]:
                        raise ValueError("shop mismatch")
                click("NBackButton")
        elif kind=="treasure":
            click("NTreasureButton")
        elif kind=="restsite":
            rest=next(x for x in rows if x["t"]=="rest")
            if any(k.startswith("NFtueConfirmButton") for k in keys()):
                send("NFtueConfirmButton")
                time.sleep(1)
            buttons=[k for k in keys() if k.startswith("NRestSiteButton:")]
            click(buttons[rest["option_index"]])
            for x in rows:
                if x["t"]=="pick":
                    select(x)
        else:
            raise ValueError(room)
        click("NProceedButton")
    for _ in range(50):
        if any(k.startswith("NGameOverScreen") for k in keys()) and int(state()[0].split()[3])==journal[-1]["hp"]:
            break
        time.sleep(.5)
    else:
        raise ValueError("terminal mismatch")
    time.sleep(2)
    (session/"request").write_text("finish")
    for _ in range(60):
        if (session/"terminal").exists():
            export()
            return
        time.sleep(.25)
    raise TimeoutError("terminal capture")


if __name__=="__main__":
    route()
