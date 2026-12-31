"""Validate completed first fights and pair PNGs with delivered synthetic input."""
import csv
import json
import struct
import sys
from pathlib import Path


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sample(folder, job, step):
    key = str(step["s"])
    png = folder / (key + ".png")
    with png.open("rb") as f:
        header = f.read(24)
        f.seek(-12, 2)
        require(header.startswith(b"\x89PNG\r\n\x1a\n") and b"IEND" in f.read(), "bad PNG")
    w, h = struct.unpack(">II", header[16:])
    require((w, h) == (1920, 1080), "unverified viewport")
    path = folder / (key + ".csv")
    with path.open(encoding="utf-8-sig") as f:
        raw = list(csv.reader(f))
    drag = step["index"] >= 0
    expected = ["move"]*18 + ["down"] + ["move"]*(18 if drag else 0) + ["up"]
    require([r[1] for r in raw] == expected, "unexpected mouse events")
    points = []
    for i, (t, kind, x, y, mask) in enumerate(raw):
        x, y = float(x)/w, float(y)/h
        require(int(mask) == int(18 <= i < len(raw)-1), "button mismatch")
        if not (0 <= x <= 1 and 0 <= y <= 1):
            require(not points and i < 17, "out of bounds")
            continue
        if not points:
            start = int(t)
        ms = (int(t)-start)/1000
        require(not points or ms >= points[-1][0], "time reversed")
        points.append([ms, round(x, 7), round(y, 7), int(mask), kind])
    down = next(p for p in points if p[-1]=="down")
    up = points[-1]
    require(up[0] > down[0] and down[2] > .75, "bad press")
    require(up[2] < .8 if drag else up[1:3] == down[1:3], "bad release")
    return dict(run=job["key"], seed=job["seed"], s=step["s"], image=f"{folder.name}/{png.name}",
                raw=f"{folder.name}/{path.name}", source="synthetic_godot_input", size=[w,h],
                trimmed=len(raw)-len(points), cursor_start=points[0][1:3],
                action=dict(card=step["card"], hand_index=step["index"], target_index=step["target"]),
                trajectory=points)


def export(batch):
    jobs = json.loads((batch.parent/"mouse-jobs/jobs.json").read_bytes())
    rows, report = [], {}
    for job in jobs:
        key = job["key"]
        folder = batch/key
        if not folder.exists():
            continue
        if not (folder/"victory").exists():
            err = folder/"excluded.txt"
            report[key] = err.read_text().splitlines()[0] if err.exists() else "unfinished"
            continue
        try:
            steps = list(map(json.loads,(folder/"steps.jsonl").read_bytes().splitlines()))
            require(steps == job["steps"], "plan mismatch")
            turns, life = map(int,(folder/"victory").read_text().split())
            fixture = json.loads((batch.parent/f"mouse-jobs/{key}.save").read_bytes())
            player = fixture["players"][0]
            require(turns == job["expected"]["rounds"] and life == min(player["max_hp"],
                    player["current_hp"] - job["expected"]["hp_lost_total"] + 6), "result mismatch")
        except (ValueError, OSError) as e:
            report[key] = str(e)
            continue
        errors = {}
        for step in steps:
            try:
                rows.append(sample(folder, job, step))
            except (ValueError, OSError) as e:
                errors[step["s"]] = str(e)
        report[key] = dict(accepted=len(steps)-len(errors), excluded=errors)
    (batch/"mouse.jsonl").write_text("".join(json.dumps(x)+"\n" for x in rows),encoding="utf8")
    (batch/"audit.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(len(rows), "samples", sum(len(x["trajectory"]) for x in rows), "points", report)


if __name__ == "__main__":
    export(Path(sys.argv[1]))
