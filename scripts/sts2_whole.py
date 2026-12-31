"""Single continuous run. Commands reference game controls, never desktop positions."""
import json
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parents[1]/"data/sts2-validation"
session = max(root.glob("whole-6*"))
source = (session/"started").read_text().strip()
journal = list(map(json.loads,(root/f"{source}.replay.jsonl").read_bytes().splitlines()))


def state():
    return (session/"state").read_text().splitlines()


def send(*targets):
    lines = state()
    keys = [line.split()[0] for line in lines[1:]]
    chosen = []
    for target in targets:
        opts = [k for k in keys if target==k] or [k for k in keys if target in k]
        if len(opts)!=1:
            raise ValueError((target,opts))
        chosen.append(opts[0])
    n = len(list(session.glob("*.cmd")))+1
    tmp = session/"pending"
    tmp.write_text(" ".join(chosen))
    tmp.rename(session/"request")
    for _ in range(100):
        time.sleep(.12)
        if (session/"ack").exists() and (session/"ack").read_text().strip().lstrip("0")==str(n):
            return
    raise TimeoutError(n)


def fight(floor, start=0, special=None):
    hand = {}
    active = False
    for r in journal:
        if r.get("floor") != floor:
            continue
        t, seq = r["t"], r["s"]
        if t=="combat_start":
            active=True
            enemies=list(r["enemies"])
            hp={e["cid"]:e["hp"] for e in enemies}
        if not active:
            continue
        if t=="combat_end":
            time.sleep(4)
            return
        if t=="spawn" and r.get("side")=="enemy":
            enemies.append(r)
            hp[r["cid"]]=r["hp"]
        if t=="draw" or (t=="generate" and r["id"] not in {"SLIMED","INFECTION"}):
            hand[r["c"]]=r["id"]
        if t=="flush":
            for c in r["flushed_c"]:
                hand.pop(c,None)
        if t=="exhaust":
            hand.pop(r["c"],None)
        if t=="hit" and r.get("dst_cid") in hp:
            hp[r["dst_cid"]]-=r["dmg"]
        if t=="death" and r.get("tgt_cid") in hp and not r.get("removal_prevented"):
            hp[r["tgt_cid"]]=0
        if t=="potion_start" and seq>=start:
            if special:
                special(r)
                continue
            print("potion",seq)
            return
        if t=="pick" and seq>=start and special:
            special(r)
        if t=="end_turn" and r["side"]=="player" and seq>=start:
            if int(state()[0].split()[1])!=floor:
                raise ValueError("wrong floor")
            send("NEndTurnButton")
            time.sleep(2)
        if t!="play":
            continue
        if r.get("auto") or r.get("play_index",0)>0:
            hand.pop(r["c"],None)
            continue
        idx=list(hand).index(r["c"])
        expected=list(hand.values())
        hand.pop(r["c"])
        if seq<start:
            continue
        for _ in range(55):
            lines=state()
            keys=[x.split()[0] for x in lines]
            actual=[x.split(":")[2] for x in keys if x.startswith("hand:")]
            live=sorted([x for x in keys if x.startswith("enemy:") and int(x.split(":")[-1])>0],key=lambda x:int(x.split(":")[1]))
            ids=[e["cid"] for e in enemies if hp[e["cid"]]>0]
            if (actual==expected and int(lines[0].split()[1])==floor and int(lines[0].split()[5])==r["turn"]
                    and [int(x.split(":")[-1]) for x in live]==[hp[i] for i in ids]
                    and any(k.startswith("NEndTurnButton") for k in keys)):
                break
            time.sleep(.25)
        else:
            raise ValueError((seq,expected,hp,lines[:8]))
        time.sleep(.75)
        target=live[ids.index(r["target_cid"])] if "target_cid" in r else "playzone"
        print(seq,actual[idx],target,flush=True)
        send(f"hand:{idx}:{r['id']}",target)


def show():
    print("\n".join(x for x in state() if not x.startswith(("NTopBar","NRelicInventory","NPotion","NDeck","NDraw","NDiscard"))))


if __name__=="__main__":
    if len(sys.argv)>1:
        send(*sys.argv[1:])
        time.sleep(1)
    show()
