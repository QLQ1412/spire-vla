"""Fetch distinct finished solo runs. Only replay uninterrupted journals."""
import json
import re
import shutil
from sts2_collect import root, fetch


def inspect_run(key, online):
    def get(suffix, url):
        path=root/f"{key}.{suffix}"
        if path.exists():
            return path.read_bytes()
        if not online:
            raise ValueError("not cached")
        raw=fetch(url)
        json.loads(raw.splitlines()[0] if suffix.endswith("jsonl") else raw)
        path.write_bytes(raw)
        return raw
    rows=list(map(json.loads,get("replay.jsonl",f"runs/{key}/replay").splitlines()))
    h,end=rows[0],rows[-1]
    if (h["build_id_full"]!="v0.111.1+cc1f9462" or h["character"]!="IRONCLAD" or
        h["player_count"]!=1 or h["game_mode"]!="standard" or h["modifiers"] or
        end["t"]!="end" or end.get("capture_status")!="complete" or
        sum(x["t"]=="header" for x in rows)!=1 or any(x["s"]!=n for n,x in enumerate(rows))):
        return
    rooms=[x for x in rows if x["t"]=="room"]
    if [x["floor"] for x in rooms]!=list(range(1,end["floors"]+1)) or len(rooms)<2:
        return
    m=json.loads(get("run.json","runs/shared/"+key))
    if m["seed"]!=h["seed"] or m["was_abandoned"] or len(m["players"])!=1:
        return
    if not m["win"] and not (end["terminal_reason"]=="death" and end["hp"]==0):
        return
    return dict(key=key,seed=h["seed"],floors=len(rooms),win=m["win"],acts=m["acts"],
                plays=sum(x["t"]=="play" for x in rows),fights=sum(x["t"]=="combat_end" for x in rows),
                asc=h["ascension"],potions=sum(x["t"]=="potion_start" for x in rows))


def main():
    out=root/"bulk.jsonl"
    seen=set()
    checked=set()
    if out.exists():
        for x in map(json.loads,out.read_bytes().splitlines()):
            seen.add(x["seed"])
            checked.add(x["key"])
    def add(key,online):
        if key in checked or not re.fullmatch("[a-f0-9]{16}",key):
            return
        checked.add(key)
        try:
            job=inspect_run(key,online)
            if job and job["seed"] not in seen:
                seen.add(job["seed"])
                with out.open("a",encoding="utf8") as f:
                    f.write(json.dumps(job)+"\n")
                print(len(seen),key,job["floors"],flush=True)
        except (ValueError,KeyError,IndexError) as exc:
            print(key,exc,flush=True)
    for path in root.glob("*.replay.jsonl"):
        if len(seen)<100:
            add(path.name[:16],False)
    for page in range(1,16):
        if len(seen)>=100 or (root/"bulk.stop").exists():
            break
        runs=json.loads(fetch(f"replays?character=IRONCLAD&build_id=v0.111.1&game_mode=standard&players=1&limit=50&page={page}"))["runs"]
        if not runs:
            break
        for r in sorted(runs,key=lambda x:x["floors_reached"]):
            if len(seen)>=100 or (root/"bulk.stop").exists() or shutil.disk_usage(root).free<15000000000:
                return
            if not r["was_abandoned"]:
                add(r["run_hash"],True)


if __name__=="__main__":
    main()
