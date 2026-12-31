"""Export teacher candidates for one plan as decisions arrive."""
import json
import subprocess
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "data/sts2-validation"
plan = root / sys.argv[1]
seeds = set(plan.read_text().splitlines())
first = "teacher-" + plan.stem.split("-")[1]
previous = {}
idle = time.monotonic()
while True:
    summary = []
    for d in sorted(root.glob("teacher-6*")):
        if d.name < first or not (d / "started").exists():
            continue
        seed = (d / "started").read_text().strip()
        if seed not in seeds:
            continue
        end = d / "ended"
        reason = end.read_text().strip() if end.exists() else "open"
        n = len(list(d.glob("*.decision")))
        last, status = previous.get(seed, (-1, ""))
        if n and (last < 0 or n >= last + 25 or reason != status):
            result = subprocess.run([sys.executable, str(Path(__file__).with_name("sts2_teacher_export.py")), d.name],
                                    stdout=subprocess.DEVNULL)
            if result.returncode == 0:
                previous[seed] = (n, reason)
                idle = time.monotonic()
        audit = d / "candidate-audit.json"
        count = json.loads(audit.read_bytes())["accepted"] if audit.exists() else 0
        summary.append(dict(seed=seed, session=d.name, decisions=n, candidates=count, status=reason))
    report = plan.with_suffix(".json")
    tmp = report.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary, indent=2))
    tmp.replace(report)
    if len(summary) == len(seeds) and all(x["status"] != "open" for x in summary):
        break
    if time.monotonic()-idle > 600 and not (root/"teacher.active").exists():
        break
    time.sleep(15)
