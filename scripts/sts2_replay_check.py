"""Check a Spire Codex journal offline. This does not run the game engine."""
import json
import sys
from pathlib import Path
from sts2_paths import GAME_DIR

root = Path(__file__).resolve().parents[1] / "data" / "sts2-validation"
run = sys.argv[1] if len(sys.argv) > 1 else "c619c8caef26f1f3"
rows = [json.loads(line) for line in (root / f"{run}.replay.jsonl").read_bytes().splitlines()]
meta = json.loads((root / f"{run}.run.json").read_bytes())
release = json.loads((GAME_DIR / 'release_info.json').read_bytes())
build = release["version"] + "+" + release["commit"]


def check(ok, label):
    if not ok:
        raise ValueError(label)


segments, complete, interrupted = [], [], []
start = None
for i, row in enumerate(rows):
    check(row["s"] == i, f"sequence gap at {i}")
    kind = row["t"]
    if kind == "header":
        check(row["build_id_full"] == build, "build mismatch")
        check(all(row[k] == meta[k] for k in ("seed", "ascension", "build_id", "game_mode")), "metadata mismatch")
        segments.append(i)
    elif kind == "combat_start":
        check(start is None, "overlapping combats")
        start = i
    elif kind == "combat_end":
        check(start is not None and all(row[k] == rows[start][k] for k in ("combat_id", "attempt_id")), "combat mismatch")
        complete.append([start, i])
        start = None
    elif kind == "end" and start is not None:
        interrupted.append([start, i])
        start = None
check(start is None and rows[-1]["t"] == "end", "unfinished file")

# Limited to the first fight. Track card instances, not screen positions.
lo, hi = complete[0]
hand, plays = {}, []
enemies = {e["cid"]: e["id"] for e in rows[lo]["enemies"]}
for r in rows[lo:hi]:
    kind = r["t"]
    if kind == "draw":
        check(r["c"] not in hand, r["s"])
        hand[r["c"]] = r["id"]
    elif kind == "exhaust" and r["c"] in hand:
        check(hand.pop(r["c"]) == r["id"], r["s"])
    elif kind == "flush":
        for c in r["flushed_c"]:
            hand.pop(c)
        check(set(hand) == set(r["retained_c"]), r["s"])
    elif kind == "death":
        if not r.get("removal_prevented"):
            enemies.pop(r["tgt_cid"])
    elif kind == "play":
        check(not r["auto"] and hand.get(r["c"]) == r["id"], r["s"])
        if "target" in r:
            check(enemies.get(r["target_cid"]) == r["target"], r["s"])
        plays.append({"before_hand": list(hand.items()), "action": r})
        hand.pop(r["c"])

report = dict(source=f"https://spire-codex.com/runs/{run}/replay", seed=meta["seed"],
              build=build, events=len(rows), segments=segments, complete=complete,
              interrupted=interrupted, first_fight_plays=len(plays), engine_verified=False)
(root / f"{run}.audit.json").write_text(json.dumps(report, indent=2), encoding="utf8")
(root / f"{run}.first-fight.jsonl").write_text(
    "".join(json.dumps(x) + "\n" for x in plays), encoding="utf8")
print(report)
