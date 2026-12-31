"""Export additional high-confidence Act 1 demonstrations without touching the pilot split.

Only decisions with explicit execution records, observed mouse edges and a subsequent
pre-action observation qualify. Recovery actions and overlapping periods are excluded.
Teacher and navigation labels live in a separate provenance file, never in model input.
"""
import csv
import hashlib
import io
import json
import math
from collections import Counter

from PIL import Image
from sts2_execution import resolve
from sts2_flow_data import sequence
from sts2_mouse_queue import DATA, atomic
from sts2_navigation import slots
from sts2_samples import boundaries,capture_path
from sts2_split_audit import edges

ROOT = DATA.parents[1]
FROZEN = ROOT / "outputs" / "sts2-act1-epoch1"
OUT = ROOT / "outputs" / "sts2-supplement"
ALLOWED = {"navigation", "teacher_mouse"}
FOCUS = {"NMerchantButton", "NBackButton", "NProceedButton", "NRestSiteButton",
         "NPotionHolder", "NPotionPopupButton", "enemy", "reward", "card", "NConfirmButton", "hand"}


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def clock(f):
    return int(f.with_suffix(".meta").read_bytes().split()[0])


def hazards(folder):
    spans = boundaries(folder)
    for pattern in ("*.internal", "*.reject", "*.recovery", "*.execution"):
        for f in folder.glob(pattern):
            if pattern == "*.execution" and json.loads(f.read_bytes()).get("source") in ALLOWED:
                continue
            t = f.stat().st_mtime_ns
            spans.append((t, t))
    return spans


def movement(f, next_file, controls, xy):
    stamp, w, h, x, y = f.with_suffix(".meta").read_text().split()
    stamp, w, h = int(stamp), int(w), int(h)
    ack = int(f.read_bytes())
    check(stamp < ack <= clock(next_file), "ack clock")
    check(w > 0 and h > 0 and 0 <= float(x) < w and 0 <= float(y) < h, "start position")
    events = [[0, float(x)/w, float(y)/h, 0, "start"]]
    button = 0
    transitions = []
    last = stamp
    for ts, kind, x, y, mask in csv.reader(f.with_suffix(".csv").read_text().splitlines()):
        ts, x, y = int(ts), float(x), float(y)
        check(last <= ts <= ack and 0 <= x < w and 0 <= y < h, "raw event")
        last = ts
        if kind in ("down", "up"):
            button = int(kind == "down")
            transitions.append(kind)
            target = xy[controls[0 if button else -1]]
            check(max(abs(x-target[0]), abs(y-target[1])) <= 2, "off target")
        else:
            check(kind == "move", "unknown event")
        check(str(button) == mask, "button mask")
        events.append([(ts-stamp)/1000, x/w, y/h, button, kind])
    check(transitions == ["down", "up"], "button sequence")
    action = sequence(events)
    down, up = edges(action)
    for point, control in ((down, controls[0]), (up, controls[-1])):
        check(max(abs(point[i]*s - xy[control][i]) for i, s in enumerate((w, h))) <= 2.001,
              "resampled off target")
    distance = math.hypot((down[0]-up[0])*w, (down[1]-up[1])*h)
    check(distance <= 2 if len(controls) == 1 else distance > 50, "movement kind")
    data = capture_path(f).read_bytes()
    with Image.open(io.BytesIO(data)) as image:
        check(image.size == (w, h) and image.format == ("JPEG" if capture_path(f).suffix==".jpg" else "PNG"), "viewport")
        image.verify()
    with Image.open(io.BytesIO(data)) as image:
        check(image.mode in ("RGB", "RGBA") and max(hi-lo for lo, hi in image.getextrema()[:3]) >= 32,
              "blank or near-blank image")
    return action, sha(data)


def receipt(f, following, controls, before, spans):
    event = json.loads(f.with_suffix(".execution").read_bytes())
    source = event["source"]
    check(source in ALLOWED and event["command"] == " ".join(controls)
          and event["floor"] == int(before[0].split()[1]), "execution source or command")
    for path in (f, following):
        check(not any(path.with_suffix(s).exists() for s in (".internal", ".reject", ".recovery", ".recovering")),
              "internal or recovery")
    start = min(f.with_suffix(s).stat().st_mtime_ns for s in (".execution", ".state"))
    if source == "teacher_mouse":
        start = min(start, f.with_suffix(".decision").stat().st_mtime_ns)
    end = following.with_suffix(".state").stat().st_mtime_ns
    check(start <= f.stat().st_mtime_ns <= end, "file chronology")
    check(not any(start <= right and left <= end for left, right in spans), "overlap")
    helper = f.with_suffix(".helper")
    decision = f.with_suffix(".decision")
    if source == "navigation":
        check(helper.read_text().strip() == event["command"] and not decision.exists(), "helper marker")
    else:
        check(not helper.exists() and event["decision"] == f.stem and
              resolve(json.loads(decision.read_bytes()), before) == event["command"], "teacher mismatch")
    return source


class State:
    def __init__(self, lines):
        self.lines = lines
        self.tokens = lines[0].split()
        self.floor = int(self.tokens[1])
        self.room = self.tokens[2]
        self.keys = {s.split()[0] for s in lines[1:]}
        self.info = dict(s.split("=", 1) for s in self.tokens if "=" in s)

    def has(self, prefix):
        return any(k.startswith(prefix) for k in self.keys)

    def potions(self):
        return self.info["potions"].split(",")

    def deck(self):
        return Counter(self.info["deck"].split(","))


def single(controls, before, after):
    """Only observable state changes. Never infer success from a click alone."""
    op = controls[0]
    if op == "NProceedButton:ProceedButton" and not before.has("map:") and after.has("map:"):
        return "open_map"
    if before.room == "MerchantRoom" and before.tokens == after.tokens:
        if (op == "NMerchantButton:MerchantButton" and not before.has("NBackButton:")
                and not after.has("NMerchantButton:") and after.has("NBackButton:BackButton")
                and after.has("NMerchantCard:")):
            return "enter_shop"
        if (op == "NBackButton:BackButton" and before.has("NMerchantCard:")
                and not after.has("NBackButton:") and after.has("NMerchantButton:")
                and after.has("NProceedButton:")):
            return "leave_shop"
    if op.startswith("NRestSiteButton:") and before.room == "RestSiteRoom":
        if not before.has("card:") and after.has("card:") and after.has("NBackButton:Close"):
            return "open_smith"
        if int(after.tokens[3]) > int(before.tokens[3]) and after.has("NProceedButton:"):
            return "heal"
    if op.startswith("reward:") and op not in after.keys:
        if op == "reward:GoldReward" and int(after.tokens[4]) > int(before.tokens[4]):
            return "take_gold"
        if op == "reward:CardReward" and not before.has("card:") and after.has("card:") and after.has("NCardRewardAlternativeButton:"):
            return "open_card_reward"
        if op == "reward:RelicReward" and any(k.startswith("NRelicInventoryHolder:") for k in after.keys-before.keys):
            return "take_relic"
        if op == "reward:PotionReward":
            a, b = before.potions(), after.potions()
            if len(a) == len(b) and [(x, y != "-") for x, y in zip(a, b) if x != y] == [("-", True)]:
                return "take_potion"
    if (before.room == "CombatRoom" and len(controls) == 2 and op.startswith("hand:")
            and controls[1].startswith("enemy:") and before.tokens[5] == after.tokens[5]
            and not before.has(("reward:", "NProceedButton:"))
            and not after.has(("hand:", "enemy:")) and after.has("reward:") and after.has("NProceedButton:")):
        return "combat_finish"


def upgrade(op, pre, confirm, post):
    if not (pre.room == "RestSiteRoom" and op.startswith("card:") and not pre.has("NConfirmButton:")
            and confirm.has("NConfirmButton:") and not post.has(("card:", "NConfirmButton:"))
            and post.has("NProceedButton:") and pre.deck() == confirm.deck()):
        return False
    old = list((pre.deck()-post.deck()).elements())
    new = list((post.deck()-pre.deck()).elements())
    if len(old) != 1 or len(new) != 1:
        return False
    name, level = old[0].rsplit("~", 1)
    return (op == "card:"+name or (op.startswith("card:"+name+"_") and op[len(name)+6:].isdigit())) and (
        new[0] == f"{name}~{int(level)+1}")


def potion(steps):
    """Require an occupied slot, a new popup, and exact consumption of that slot."""
    first, second = steps[:2]
    holder, popup = first["cmd"][0], second["cmd"][0]
    a, b, c = first["pre"], second["pre"], second["post"]
    if (not holder.startswith("NPotionHolder:") or a.has("NPotionPopupButton:")
            or popup not in ("NPotionPopupButton:UseButton", "NPotionPopupButton:DiscardButton")
            or c.has("NPotionPopupButton:") or a.potions() != b.potions()):
        return
    index = slots(a.lines).index((holder, True))
    expected = a.potions()
    check(expected[index] != "-", "empty potion slot")
    expected[index] = "-"
    if c.potions() == expected:
        return ["select_potion", "use_potion" if popup.endswith(":UseButton") else "discard_potion"]
    if len(steps) < 3 or c.potions() != b.potions() or not popup.endswith(":UseButton"):
        return
    third = steps[2]
    target = third["cmd"][0]
    dest = third["post"]
    if (target.startswith("enemy:") and c.tokens[5] == a.tokens[5] == dest.tokens[5]
            and target not in dest.keys and dest.potions() == expected):
        return ["select_potion", "arm_potion", "target_potion"]


def inspect(f, following, spans):
    ident, *controls = f.with_suffix(".cmd").read_text().split()
    check(ident == f.stem and len(controls) == (2 if controls[0].startswith("hand:") else 1), "command")
    before = State(f.with_suffix(".state").read_text().splitlines())
    after = State(following.with_suffix(".state").read_text().splitlines())
    check(0 <= before.floor <= 17 and before.tokens[1:3] == after.tokens[1:3], "floor or room")
    check(f.with_suffix(".after").read_text().splitlines()[0].split()[1:3] == before.tokens[1:3],
          "intermediate room change")
    source = receipt(f, following, controls, before.lines, spans)
    xy = {}
    for key, x, y in map(str.split, before.lines[1:]):
        if key in controls:
            check(key not in xy, "ambiguous control")
            xy[key] = (int(x), int(y))
    check(len(xy) == len(controls), "missing control")
    if controls==["NPotionPopupButton:UseButton"]:
        from sts2_potion_visibility import visibility
        check(visibility(capture_path(f),xy[controls[0]])["visible"],"invisible potion menu")
    action, image_hash = movement(f, following, controls, xy)
    return dict(pre=before, post=after, cmd=controls, source=source, action=action, sha256=image_hash,
                image=capture_path(f).relative_to(DATA).as_posix(), next_id=following.stem, chain=f.stem)


def candidates(folder, frozen, excluded):
    files = sorted(folder.glob("*.ack"), key=clock)
    spans = hazards(folder)
    pending = {}
    for i, f in enumerate(files):
        if capture_path(f) in frozen:
            continue
        try:
            op = f.with_suffix(".cmd").read_text().split()[1].split(":")[0]
            if op not in FOCUS:
                continue
            check(i+1 < len(files), "no next state")
            check(f.with_suffix(".execution").exists(), "no explicit receipt")
            pending[i] = inspect(f, files[i+1], spans)
        except (OSError, IndexError, KeyError, TypeError, ValueError) as exc:
            excluded[str(exc) if type(exc) is ValueError else type(exc).__name__] += 1
    for i, row in pending.items():
        if "outcome" in row:
            continue
        try:
            outcome = single(row["cmd"], row["pre"], row["post"])
            if outcome:
                row["outcome"] = outcome
            elif i+1 in pending and row["cmd"][0].startswith("card:"):
                other = pending[i+1]
                if other["cmd"] == ["NConfirmButton:Confirm"] and upgrade(
                        row["cmd"][0], row["pre"], row["post"], other["post"]):
                    row["outcome"], other["outcome"] = "select_upgrade", "confirm_upgrade"
                    other["chain"] = row["chain"]
            elif i+1 in pending and row["cmd"][0].startswith("NPotionHolder:"):
                sequence_rows = [pending[j] for j in range(i, i+3) if j in pending]
                for step, label in zip(sequence_rows, potion(sequence_rows) or []):
                    step["outcome"] = label
                    step["chain"] = row["chain"]
        except (KeyError, IndexError, ValueError):
            pass
    for row in pending.values():
        if "outcome" not in row:
            excluded["unconfirmed"] += 1
            continue
        row["floor"] = row.pop("pre").floor
        row.pop("post")
        yield row


def main():
    manifest = json.loads((FROZEN/"manifest.json").read_bytes())
    frozen = set()
    owners = {}
    seeds = {}
    for split in ("train", "val"):
        raw = (FROZEN/f"act1-{split}.jsonl").read_bytes()
        check(sha(raw) == manifest[split], "manifest mismatch")
        for item in map(json.loads, raw.splitlines()):
            path = DATA/item["image"]
            check(path not in frozen, "duplicate frozen path")
            frozen.add(path)
            if path.parent not in owners:
                seed = (path.parent/"started").read_text().strip()
                check(seed not in seeds, "duplicate seed")
                owners[path.parent] = (seed, split)
                seeds[seed] = split
            check(owners[path.parent][1] == split, "folder crossover")
    rows = {"train": [], "val": []}
    excluded = {name: Counter() for name in rows}
    for folder, (seed, split) in owners.items():
        for row in candidates(folder, frozen, excluded[split]):
            rows[split].append(dict(seed=seed, **row))
    # Byte-identical files have equal sizes. Avoid reading unrelated frozen PNGs.
    sizes = {(DATA/r["image"]).stat().st_size for group in rows.values() for r in group}
    counts = Counter(r["sha256"] for group in rows.values() for r in group)
    # A stale frame can collide with an unconfirmed command as well as frozen examples.
    candidate_paths = {DATA/r["image"] for group in rows.values() for r in group}
    for folder in owners:
        for ack in folder.glob("*.ack"):
            f = capture_path(ack)
            if f not in candidate_paths and f.is_file() and f.stat().st_size in sizes:
                counts[sha(f.read_bytes())] += 1
    OUT.mkdir(parents=True, exist_ok=True)
    report = dict(frozen_sha256=manifest)
    for name, group in rows.items():
        conflicts = {r["chain"] for r in group if counts[r["sha256"]] > 1}
        selected = [row for row in group if row["chain"] not in conflicts]
        excluded[name]["duplicate_png_or_chain"] += len(group)-len(selected)
        flow = [dict(image=r["image"], action=r.pop("action")) for r in selected]
        for file, records in [(f"act1-{name}.jsonl", flow), (f"provenance-{name}.jsonl", selected)]:
            atomic(OUT/file, "".join(json.dumps(r)+"\n" for r in records))
        report[name] = dict(accepted=len(selected), excluded=excluded[name],
                            seeds=len({r["seed"] for r in selected}),
                            sources=Counter(r["source"] for r in selected),
                            outcomes=Counter(r["outcome"] for r in selected),
                            sha256=sha((OUT/f"act1-{name}.jsonl").read_bytes()))
    atomic(OUT/"report.json", json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
