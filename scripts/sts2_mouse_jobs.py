"""Make isolated combat fixtures. Never write to game saves."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "data/sts2-validation"
OUT = ROOT / "mouse-jobs"


def prepare(key):
    rows = list(map(json.loads, (ROOT / f"{key}.replay.jsonl").read_bytes().splitlines()))
    lo, hi = json.loads((ROOT / f"{key}.audit.json").read_bytes())["complete"][0]
    h, start = rows[0], rows[lo]
    save = json.loads((ROOT / "test-pre-engine.save").read_bytes())
    player = save["players"][0]
    save["ascension"] = h["ascension"]
    save["rng"]["seed"] = h["seed"]
    save["acts"][0]["id"] = "ACT." + next(r["name"] for r in rows if r["t"] == "act")
    save["acts"][0]["rooms"]["normal_encounter_ids"][0] = "ENCOUNTER." + start["encounter"]
    player.update(current_hp=h["starting_max_hp"], max_hp=h["starting_max_hp"])
    player["relics"] = player["relics"][:1]
    for r in rows[:lo]:
        if r["t"] == "deck":
            if any(c["up"] for c in r["cards"]):
                raise ValueError("unsupported upgrade")
            player["deck"] = [dict(id="CARD."+c["id"],floor_added_to_deck=c.get("added_floor",1)) for c in r["cards"]]
        elif r["t"] == "relic":
            player["relics"].append(dict(id="RELIC."+r["id"], floor_added_to_deck=1))
        elif r["t"] in ("hp","max_hp"):
            player["current_hp"] = r["hp"]
            if "max_hp" in r:
                player["max_hp"] = r["max_hp"]
        elif r["t"] == "gold":
            player["gold"] = r["gold"]
    enemies = start["enemies"]
    ids = [e["cid"] for e in enemies]
    hp = [e["hp"] for e in enemies]
    plays = {x["action"]["s"]: x for x in map(json.loads,(ROOT/f"{key}.first-fight.jsonl").read_bytes().splitlines())}
    steps = []
    life = player["current_hp"]
    for r in rows[lo:hi]:
        t = r["t"]
        if t == "energy" and (r.get("src") == "turn" or r["d"] > 0):
            energy = r["energy"]
        elif t == "hit":
            if r.get("dst_cid") in ids:
                hp[ids.index(r["dst_cid"])] -= r["dmg"]
            elif r["dst"] == "player":
                life -= r["dmg"]
        elif t == "hp" and r.get("dst") == "player":
            life = r["hp"]
        elif t == "play" or (t == "end_turn" and r["side"] == "player"):
            cards = plays[r["s"]]["before_hand"] if t == "play" else []
            idx = cards.index([r["c"],r["id"]]) if cards else -1
            steps.append(dict(s=r["s"],turn=r.get("turn",r.get("round")),hand=[c[1] for c in cards],
                              index=idx,card=r.get("id","END_TURN"),life=life,hp=hp.copy(),energy=energy,
                              target=ids.index(r["target_cid"]) if "target_cid" in r else -1))
            energy -= r.get("cost_paid",0)
    (OUT/f"{key}.save").write_text(json.dumps(save), encoding="utf8")
    return dict(key=key,seed=h["seed"],enemies=[e["id"] for e in enemies],steps=steps,
                expected=rows[hi],upfront=start["rng_state"]["up_front"],floor=start["floor"])


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    jobs = [prepare("c619c8caef26f1f3")]
    jobs.extend(prepare(json.loads(x)["run"]) for x in (ROOT/"queue.jsonl").read_bytes().splitlines())
    (OUT/"jobs.json").write_text(json.dumps(jobs,indent=2),encoding="utf8")
    print(len(jobs),sum(len(j["steps"]) for j in jobs))
