"""Screen-quality audit of frozen rows using cached 64x36 RGB thumbnails."""
from sts2_visual_baseline import ROOT, DATA, OUT, thumbnails, split, atomic
from collections import Counter, defaultdict
import json
import numpy as np


def edges(row):
    a = np.array(row["action"])
    transitions = np.flatnonzero(np.diff(a[:, 2] >= .5)) + 1
    if len(transitions) != 2:
        raise ValueError(row["image"])
    return a[transitions, :2] * [1920, 1080]


def stats(c):
    out = dict(n=c["n"], adjacent=c["adjacent"])
    for key in ("black", "low_contrast", "different", "exact", "near",
                "exact_different", "near_different", "near_5_different"):
        denom = c["n"] if key in ("black", "low_contrast") else c["adjacent"]
        out[key] = c[key]
        out[key + "_rate"] = round(c[key] / denom, 7) if denom else None
    out["near_among_different"] = round(c["near_different"] / c["different"], 7) if c["different"] else None
    return out


def audit(name, manifest):
    rows = split(name)
    features = thumbnails(rows, name, manifest[name])
    groups = defaultdict(Counter)
    last = {}
    flagged = []
    for i in sorted(range(len(rows)), key=lambda i: (rows[i]["image"].split("/")[0],
                                                      int((DATA / rows[i]["image"]).stem))):
        row = rows[i]
        path = DATA / row["image"]
        controls = path.with_suffix(".cmd").read_text(encoding="utf8").split()[1:]
        if len(controls) not in (1, 2):
            raise ValueError(row["image"])
        kind = "drag" if len(controls) == 2 else "click"
        category = kind + "/" + "->".join(c.split(":")[0] for c in controls)
        rgb = features[i].astype(float)
        light = rgb.reshape(-1, 3) @ [.299, .587, .114]
        counts = dict(n=1, black=int(light.max() <= 8), low_contrast=int(light.std() < 8))
        info = dict(image=row["image"], category=category, mean_light=round(light.mean(), 3),
                    std_light=round(light.std(), 3))
        if path.parent in last:
            j = last[path.parent]
            rmse = np.sqrt(np.mean((rgb - features[j])**2))
            delta = np.linalg.norm(edges(row) - edges(rows[j]), axis=1).max()
            counts.update(adjacent=1, different=int(delta > 32), exact=int(rmse == 0),
                          near=int(rmse <= 2), exact_different=int(rmse == 0 and delta > 32),
                          near_different=int(rmse <= 2 and delta > 32),
                          near_5_different=int(rmse <= 5 and delta > 32))
            info.update(previous=rows[j]["image"], rgb_rmse=round(rmse, 4),
                        max_edge_distance_px=round(delta, 3))
            if rmse == 0:
                info["identical_png_bytes"] = path.read_bytes() == (DATA / rows[j]["image"]).read_bytes()
        if counts["low_contrast"] or counts.get("near_5_different") or counts.get("exact"):
            flagged.append(info)
        for key in ("all", kind, category):
            groups[key].update(counts)
        last[path.parent] = i
    print(name, groups["all"])
    return dict(groups={k: stats(v) for k, v in sorted(groups.items())}, flagged=flagged)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((OUT / "manifest.json").read_bytes())
    report = dict(manifest=manifest,
                  method="64x36 box thumbnails, RGB 0-255. Black if max BT.601 luma <= 8, "
                         "low contrast if luma std < 8. Exact if thumbnail RMSE = 0, near <= 2 "
                         "(including exact), near_5 <= 5. Different if either button edge moves "
                         ">32 original pixels. Compare successive retained rows per run sorted by "
                         "timestamp, group by later row. Black/contrast rates use n, pair rates "
                         "use adjacent, near_among_different uses different. Flags are candidates "
                         "for review, not proof of stale frames.")
    for name in ("train", "val"):
        report[name] = audit(name, manifest)
    atomic(ROOT / "screen-audit.json", json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
