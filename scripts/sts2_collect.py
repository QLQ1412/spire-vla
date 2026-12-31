"""Collect up to ten distinct public Ironclad seeds with usable first combats."""
import gzip
import io
import json
import re
import subprocess
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "data/sts2-validation"


def prepare_jobs():
    out = root / "queue.jsonl"
    if not out.exists():
        return
    jobs = []
    for line in out.read_bytes().splitlines():
        item = json.loads(line)
        key = item["run"]
        report = json.loads((root / f"{key}.audit.json").read_bytes())
        lo, hi = report["complete"][0]
        rows = [json.loads(x) for x in (root / f"{key}.replay.jsonl").read_bytes().splitlines()[:hi+1]]
        plays = {}
        for raw in (root / f"{key}.first-fight.jsonl").read_bytes().splitlines():
            sample = json.loads(raw)
            a = sample["action"]
            hand = sample["before_hand"]
            plays[a["s"]] = dict(s=a["s"], type="play", turn=a["turn"],
                                 hand=[name for c,name in hand], card=a["id"],
                                 log_index=hand.index([a["c"], a["id"]]),
                                 target=a.get("target"), target_cid=a.get("target_cid"))
        actions = []
        for row in rows[lo:hi]:
            if row["s"] in plays:
                actions.append(plays[row["s"]])
            elif row["t"] == "end_turn" and row["side"] == "player":
                actions.append(dict(s=row["s"], type="end_turn", turn=row["round"]))
        jobs.append(dict(run=key, seed=item["seed"], ascension=rows[0]["ascension"],
                         build=report["build"], start=rows[lo], actions=actions,
                         expected=rows[hi], engine_verified=False))
    (root / "first-fight-jobs.jsonl").write_text(
        "".join(json.dumps(j)+"\n" for j in jobs), encoding="utf8")
    print(len(jobs), "jobs", sum(len(j["actions"]) for j in jobs), "actions")


def fetch(endpoint):
    time.sleep(1)
    data = subprocess.check_output([
        "curl.exe", "-fsS", "--max-time", "35", "--retry", "2",
        "--max-filesize", "16000000", "https://spire-codex.com/api/" + endpoint])
    if data.startswith(b"\x1f\x8b"):
        data = gzip.GzipFile(fileobj=io.BytesIO(data)).read(32000001)
    if len(data) > 32000000:
        raise ValueError("oversize")
    return data


def collect():
    out = root / "queue.jsonl"
    queue = [json.loads(x) for x in out.read_bytes().splitlines()] if out.exists() else []
    seeds = {"CR72U7LADUH4", *(x["seed"] for x in queue)}
    if len(queue) >= 10:
        return
    runs = json.loads(fetch("replays?character=IRONCLAD&build_id=v0.111.1&game_mode=standard&players=1&limit=50"))["runs"]
    print("Candidates", len(runs), flush=True)
    for r in runs:
        key = r["run_hash"]
        if not re.fullmatch("[a-f0-9]{16}", key) or r["was_abandoned"] or key == "c619c8caef26f1f3":
            continue
        try:
            journal = root / f"{key}.replay.jsonl"
            data = journal.read_bytes() if journal.exists() else fetch(f"runs/{key}/replay")
            h = json.loads(data.splitlines()[0])
            if (h["seed"] in seeds or h["build_id_full"] != "v0.111.1+cc1f9462"
                    or h["character"] != "IRONCLAD" or h["game_mode"] != "standard"):
                continue
            meta = root / f"{key}.run.json"
            raw = meta.read_bytes() if meta.exists() else fetch("runs/shared/" + key)
            if len(json.loads(raw)["players"]) != 1:
                continue
            if not journal.exists():
                journal.write_bytes(data)
            if not meta.exists():
                meta.write_bytes(raw)
            result = subprocess.run([sys.executable, str(Path(__file__).with_name("sts2_replay_check.py")), key],
                                    capture_output=True)
            if result.returncode:
                print(key, result.stderr.splitlines()[-1], flush=True)
                continue
            report = json.loads((root / f"{key}.audit.json").read_bytes())
            if not report["first_fight_plays"] or any(a < report["complete"][0][0] for a,b in report["interrupted"]):
                continue
            item = dict(run=key, seed=h["seed"], fights=len(report["complete"]),
                        plays=report["first_fight_plays"], engine_verified=False)
            with out.open("a", encoding="utf8") as f:
                f.write(json.dumps(item)+"\n")
            queue.append(item)
            seeds.add(h["seed"])
            print(len(queue), item, flush=True)
            if len(queue) >= 10:
                break
        except (ValueError, KeyError, IndexError, OSError, subprocess.CalledProcessError) as e:
            print(key, str(e)[:160], flush=True)


if __name__ == "__main__":
    collect()
    prepare_jobs()
