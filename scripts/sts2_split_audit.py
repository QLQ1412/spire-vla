"""Read-only CPU audit of a frozen Act 1 mouse-policy split."""
import argparse
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from PIL import Image
from sts2_flow_data import sequence
from sts2_samples import boundaries, require_mouse

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "sts2-audit"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def describe(values):
    if not values:
        return {}
    values = sorted(values)
    return dict(min=values[0], median=median(values), p95=values[round(.95*(len(values)-1))],
                max=values[-1])


def edges(points):
    if len(points) != 32:
        raise ValueError("length")
    transitions = []
    for i, (u, v, button, dt) in enumerate(points):
        if not (0 <= u <= 1 and 0 <= v <= 1 and button in (0, 1)
                and math.isfinite(dt) and dt >= 0):
            raise ValueError("invalid action")
        if i == 0 or button != points[i-1][2]:
            transitions.append((i, button))
    if [b for _, b in transitions] != [0, 1, 0] or transitions[-1][0] != 31:
        raise ValueError("button sequence")
    return points[transitions[1][0]], points[-1]


def session(folder):
    files = sorted(folder.glob("*.ack"),
                   key=lambda p: int(p.with_suffix(".meta").read_bytes().split()[0]))
    following = dict(zip(files, files[1:] + [None]))
    source = {row["image"]: row for row in map(json.loads, (folder / "mouse-v2.jsonl").read_bytes().splitlines())}
    return (folder / "started").read_text().strip(), following, boundaries(folder), source


def inspect(path, row, following, spans, source, full, validate):
    ack = path.with_suffix(".ack")
    require_mouse(ack, following[ack], spans)
    if not path.with_suffix(".decision").is_file():
        raise ValueError("missing teacher decision")
    original = source[path.name]
    if validate and validate(ack, following[ack], extended=True, spans=spans) != original:
        raise ValueError("raw event mismatch")
    cmd = path.with_suffix(".cmd").read_text().split()[1:]
    if cmd != original["controls"] or row["action"] != sequence(original["events"]):
        raise ValueError("export mismatch")
    down, up = edges(row["action"])
    state = path.with_suffix(".state").read_text().splitlines()
    keys = {k: (int(x), int(y)) for k, x, y in map(str.split, state[1:])}
    floor, room = state[0].split()[1:3]
    floor = int(floor)
    op = cmd[0].split(":")[0]
    if floor < 0 or floor > 17 or (floor == 17 and op == "map"):
        raise ValueError("outside Act 1")
    data = path.read_bytes() if full else None
    with Image.open(io.BytesIO(data) if full else path) as image:
        w, h = image.size
        if [w, h] != original["viewport"]:
            raise ValueError("viewport mismatch")
        if full and not validate:
            image.verify()
    err = max(abs(point[i]*size - keys[key][i])
              for point, key in ((down, cmd[0]), (up, cmd[-1]))
              for i, size in enumerate((w, h)))
    if err > 2.001:
        raise ValueError("edge off target")
    distance = math.hypot((down[0]-up[0])*w, (down[1]-up[1])*h)
    return state, cmd, floor, room, op, f"{w}x{h}", err, digest(data) if full else None, round(distance, 3)


def audit(split, data, full, source_check=False):
    validate = None
    if source_check:
        from sts2_mouse_audit import validate
    manifest = json.loads((split / "manifest.json").read_bytes())
    report = {"split": str(split), "verify_png_and_hash": full, "raw_event_and_teacher_check": source_check}
    groups = {}
    problems = []
    for name in ("train", "val"):
        raw = (split / f"act1-{name}.jsonl").read_bytes()
        if digest(raw) != manifest[name]:
            raise ValueError(f"manifest mismatch for {name}")
        lines = raw.splitlines()
        cache = {}
        counts = defaultdict(Counter)
        signatures = defaultdict(Counter)
        groups[name] = signatures
        times, errors = [], []
        png_groups = defaultdict(list)
        displacements = defaultdict(list)
        for i, line in enumerate(lines, 1):
            path = None
            try:
                row = json.loads(line)
                if set(row) != {"image", "action"}:
                    raise ValueError("schema")
                path = data / row["image"]
                signatures["paths"][row["image"]] += 1
                if path.parent not in cache:
                    cache[path.parent] = session(path.parent)
                seed, following, spans, source = cache[path.parent]
                signatures["folders"][path.parent.name] += 1
                signatures["seeds"][seed] += 1
                state, cmd, floor, room, op, size, err, png, distance = inspect(
                    path, row, following, spans, source, full, validate)
                if png:
                    signatures["png_sha256"][png] += 1
                    png_groups[png].append({"path": row["image"], "cmd": cmd,
                                            "edges": [p[:2] for p in edges(row["action"])]})
                signatures["state_text"][digest("\n".join(state).encode())] += 1
                signatures["controls"][" ".join(cmd)] += 1
                counts["samples_by_seed"][seed] += 1
                counts["floor"][floor] += 1
                counts["room"][room] += 1
                counts["op"][op] += 1
                counts["viewport"][size] += 1
                motion = "drag" if len(cmd) > 1 else "click"
                displacements[motion].append(distance)
                counts["motion"][motion] += 1
                counts["receipt"]["explicit" if path.with_suffix(".execution").exists() else "legacy"] += 1
                if op == "hand":
                    counts["card"][cmd[0].split(":")[2]] += 1
                    counts["card_slot"][cmd[0].split(":")[1]] += 1
                    counts["card_target"][cmd[-1].split(":")[0]] += 1
                if floor >= 12:
                    counts["late_by_seed"][seed] += 1
                if floor == 17 and any(k.startswith("enemy:") for k in state):
                    counts["boss_by_seed"][seed] += 1
                times.append(round(1000 * sum(p[-1] for p in row["action"]), 3))
                errors.append(round(err, 5))
            except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
                problems.append(dict(split=name, line=i, path=str(path), reason=str(exc)))
            if i % 1000 == 0:
                print(name, i, "/", len(lines), "issues", len(problems), flush=True)
        report[name] = dict(rows=len(lines), checked=len(times), sha256=digest(raw),
                            unique={k: len(v) for k, v in signatures.items()},
                            duplicate_png={k: v for k, v in png_groups.items() if len(v) > 1},
                            down_to_up_distance_px={k: describe(v) for k, v in displacements.items()},
                            duration_ms=describe(times), edge_max_axis_error_px=describe(errors),
                            **counts)
        print(name, len(lines), report[name]["unique"], dict(counts["op"]), flush=True)
    train, val = groups["train"], groups["val"]
    overlap = {}
    for key in train.keys() | val.keys():
        common = train[key].keys() & val[key].keys()
        overlap[key] = dict(distinct=len(common), val_rows=sum(val[key][k] for k in common))
    report["overlap"] = overlap
    report["issues"] = problems
    report["notes"] = [
        "PNG matches mean byte-identical files. State text and control matches do not imply image leakage.",
        "Coverage uses accepted rows only. Boss means floor 17 with enemies. Counts are not win rates.",
        "Trajectories are teacher-generated. The comparison source is mouse-v2, not a live replay.",
        "Legacy rows predate mandatory execution receipts. Marker and recovery checks still apply.",
    ]
    print("overlap", overlap, "issues", len(problems), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=ROOT / "outputs" / "sts2-act1-epoch1")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "sts2-validation")
    parser.add_argument("--quick", action="store_true", help="skip full-file hashes and PNG verification")
    parser.add_argument("--source", action="store_true",
                        help="also revalidate raw events, teacher decisions and transitions with local SpireNet")
    args = parser.parse_args()
    report = audit(args.split, args.data, not args.quick, args.source)
    OUT.mkdir(parents=True, exist_ok=True)
    destination = OUT / ("quick.json" if args.quick else "audit.json")
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if report["issues"] or any(report["overlap"].get(key, {}).get("distinct")
                               for key in ("paths", "folders", "seeds", "png_sha256")):
        raise SystemExit(1)
