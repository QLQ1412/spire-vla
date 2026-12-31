"""Show batch coverage, counting only audited unique complete episodes."""
import json,time
from pathlib import Path

root=Path(__file__).resolve().parents[1]/"data/sts2-validation"

def rows(path):
    return list(map(json.loads,path.read_bytes().splitlines())) if path.exists() else []

def status():
    jobs=rows(root/"bulk.jsonl")
    attempts=rows(root/"batch.jsonl")
    complete={}
    for j in jobs:
        key=j["key"]
        marker=root/(key+".whole.txt")
        if not marker.exists():
            continue
        d=root/marker.read_text().strip()
        if not (d/"audit.json").exists():
            continue
        a=json.loads((d/"audit.json").read_bytes())
        if a["run"]==key and not a["missing"] and a["floors"]==j["floors"] and a["samples"]==len(rows(d/"episode.jsonl")):
            complete[j["seed"]]=a
    failed={x["seed"] for x in attempts if not x["ok"]}-complete.keys()
    info=dict(candidates=len(jobs),complete=len(complete),failed=len(failed),
              samples=sum(a["samples"] for a in complete.values()),
              points=sum(a["points"] for a in complete.values()))
    d=max(root.glob("whole-6*"),default=None)
    if d and (d/"started").exists() and not (d/"returned").exists() and not (d/"audit.json").exists():
        key=(d/"started").read_text().strip()
        info["latest_session"]=dict(run=key,session=d.name,recorded=len(list(d.glob("*.csv"))))
        if (d/"state").exists():
            info["latest_session"].update(state=(d/"state").read_text().splitlines()[0],
                seconds_since_update=round(time.time()-(d/"state").stat().st_mtime,1))
    if (root/"whole.arm").exists():
        info["pending"]=(root/"whole.arm").read_text().strip()
    return info

if __name__=="__main__":
    print(json.dumps(status(),indent=2))
