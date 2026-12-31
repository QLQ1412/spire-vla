"""One local client, one unique seed at a time. Resume from batch.jsonl."""
import json, time, sys, subprocess, shutil, re, msvcrt
from pathlib import Path

root=Path(__file__).resolve().parents[1]/"data/sts2-validation"
arm=root/"whole.arm"
stop=root/"whole.stop"
history=root/"batch.jsonl"

def rows(path):
    return list(map(json.loads,path.read_bytes().splitlines())) if path.exists() else []

def wait(test, seconds):
    for _ in range(seconds):
        if stop.exists():
            raise SystemExit("stop requested")
        if test():
            return
        time.sleep(1)
    raise TimeoutError("game did not acknowledge request")

def run(job):
    key=job["key"]
    if not re.fullmatch("[0-9a-f]{16}",key):
        raise ValueError(key)
    h=rows(root/(key+".replay.jsonl"))[0]
    template=json.loads((root/"whole-template.save").read_bytes())
    template["players"][0]["unlock_state"]=h["unlock_state"]
    (root/(key+".whole.save")).write_text(json.dumps(dict(job,template=template)))
    previous=max(root.glob("whole-6*"))
    tmp=root/"batch.pending"
    tmp.write_text(key)
    tmp.rename(arm)
    print("armed",key,job["floors"],flush=True)
    try:
        wait(lambda:not arm.exists(),240)
    finally:
        if arm.exists() and arm.read_text()==key:
            arm.rename(root/(key+".expired"))
    d=max(root.glob("whole-6*"))
    if d==previous or (d/"started").read_text().strip()!=key:
        raise RuntimeError("session mismatch")
    wait(lambda:(d/"state").exists(),90)
    with (d/"driver.log").open("w") as log:
        try:
            rc=subprocess.run([sys.executable,"-u",str(Path(__file__).with_name("sts2_route.py")),key],
                              stdout=log,stderr=log,timeout=8800).returncode
        except subprocess.TimeoutExpired:
            rc=124
    if stop.exists():
        raise SystemExit("stopped")
    if not (d/"terminal").exists() and not (d/"returned").exists():
        (d/"request").write_text("finish")
    wait(lambda:(d/"returned").exists(),120)
    ok=rc==0 and (d/"audit.json").exists()
    if ok:
        (root/(key+".whole.txt")).write_text(d.name)
    else:
        (d/"stopped.txt").write_text((d/"driver.log").read_text(errors="replace")[-1200:],encoding="utf8")
    record=dict(key=key,seed=job["seed"],session=d.name,ok=ok,commands=len(list(d.glob("*.csv"))))
    print(record,flush=True)
    with history.open("a") as f:
        f.write(json.dumps(record)+"\n")

if __name__=="__main__":
    lock=(root/"batch.lock").open("a+b")
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    while not stop.exists():
        seen={r["seed"] for r in rows(history)}
        jobs=[j for j in rows(root/"bulk.jsonl") if j["seed"] not in seen and not (root/(j["key"]+".whole.txt")).exists()]
        if not jobs:
            break
        used=sum(x.stat().st_size for x in root.rglob("*") if x.is_file())
        if used>45_000_000_000 or shutil.disk_usage(root).free<15_000_000_000:
            raise SystemExit("storage limit")
        run(min(jobs,key=lambda j:j["floors"]+2*j["potions"]))
