"""One-nearest-neighbor mouse policy with CPU-only screenshot thumbnails."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

from collections import defaultdict
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
from sts2_flow_eval import DATA, OUT, atomic, measure, seeds, split, summarize

ROOT = OUT.parent / "sts2-baseline"
SIZE = (64, 36)


def thumbnails(rows, name, digest):
    """Invalidate a cached row when the source image size or modification time changes."""
    cache = ROOT / f"{name}-{digest}-rgb64-v1.npz"
    frames = np.empty((len(rows), SIZE[1], SIZE[0], 3), dtype=np.uint8)
    stamps = np.full((len(rows), 2), -1, dtype=np.int64)
    if cache.exists():
        with np.load(cache, allow_pickle=False) as arr:
            stamps[:] = arr["stamps"]
            frames[:] = arr["frames"]

    def save():
        tmp = cache.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(f, frames=frames, stamps=stamps)
        tmp.replace(cache)

    updated = 0
    start = time.monotonic()
    for i, row in enumerate(rows):
        path = DATA / row["image"]
        stat = path.stat()
        stamp = (stat.st_size, stat.st_mtime_ns)
        if tuple(stamps[i]) == stamp:
            continue
        with Image.open(path) as im:
            if im.size != (1920, 1080):
                raise ValueError(f"Unexpected image size for {path}")
            frames[i] = im.reduce(30).convert("RGB")
        stamps[i] = stamp
        updated += 1
        if updated % 1000 == 0:
            save()
            print(f"{name}: {i+1}/{len(rows)} in {time.monotonic()-start:.1f}s", flush=True)
    if updated:
        save()
    return frames.reshape(len(rows), -1)


def nearest(bank, queries):
    # Float64 exactly represents the integer dot products of these 6912 channels.
    q = queries.astype(np.float64)
    q2 = np.einsum("ij,ij->i", q, q)
    best = np.full(len(q), np.inf)
    index = np.full(len(q), -1, dtype=int)
    for start in range(0, len(bank), 512):
        b = bank[start:start+512].astype(np.float64)
        dist = q2[:, None] + np.einsum("ij,ij->i", b, b) - 2 * (q @ b.T)
        loc = dist.argmin(axis=1)
        score = dist[np.arange(len(q)), loc]
        better = score < best
        best[better] = score[better]
        index[better] = start + loc[better]
    return index, np.sqrt(best / q.shape[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-manifest", type=Path, help="JSONL from separate test seeds")
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    train, val = split("train"), split("val")
    manifest = json.loads((OUT / "manifest.json").read_bytes())
    report = dict(manifest=manifest, train_n=len(train), validation_n=len(val), split="validation")
    folder, name, digest = ROOT, "val", manifest["val"]
    if args.test_manifest:
        data = args.test_manifest.read_bytes()
        test = list(map(json.loads, data.splitlines()))
        test_seeds = seeds(test)
        overlap = test_seeds & (seeds(train) | seeds(val))
        if overlap:
            parser.error(f"Test seeds overlap train or validation: {sorted(overlap)}")
        digest = hashlib.sha256(data).hexdigest()
        name, val = "test", test
        report.update(split=name, test_sha256=digest, test_seeds=sorted(test_seeds), test_n=len(test))
        folder = ROOT / f"test-{digest}"
        folder.mkdir(parents=True, exist_ok=True)
        if args.test_manifest.resolve() in {folder / "predictions.jsonl", folder / "metrics.json"}:
            parser.error("Output paths must differ from the input manifest")
    print("Results:", folder)
    bank = thumbnails(train, "train", manifest["train"])
    queries = thumbnails(val, name, digest)
    idx, rmse = nearest(bank, queries)
    assert np.all(idx >= 0)
    recomputed = np.sqrt(np.mean((queries.astype(float) - bank[idx])**2, axis=1))
    np.testing.assert_allclose(rmse, recomputed)
    # A derangement preserves the exact action marginal while breaking visual conditioning.
    order = np.random.default_rng(42).permutation(len(val))
    shuffled = idx.copy()
    shuffled[order] = idx[np.roll(order, 1)]
    report.update(evaluated_n=len(val),
                  features="64x36 RGB box average, Euclidean 1-NN",
                  distinct_matches=len(set(idx)), exact_thumbnails=int((rmse == 0).sum()),
                  shuffled_seed=42)
    records = []
    methods = {"nearest": idx}
    if len(val) > 1:
        methods["shuffled"] = shuffled
    for method, indices in methods.items():
        groups = defaultdict(list)
        for i, row in enumerate(val):
            # Labels below are for stratified reporting only. Neighbors are already fixed.
            path = DATA / row["image"]
            controls = path.with_suffix(".cmd").read_text(encoding="utf8").split()[1:]
            if len(controls) not in (1, 2):
                raise ValueError(f"Unexpected controls for {path}")
            kind = "drag" if len(controls) == 2 else "click"
            category = kind + "/" + "->".join(c.split(":")[0] for c in controls)
            selected = train[indices[i]]
            metrics = measure(row["action"], selected["action"], [1920, 1080])
            for group in ("all", kind, category):
                groups[group].append(metrics)
            if method == "nearest":
                records.append(json.dumps(dict(image=row["image"], category=category,
                    neighbor=selected["image"], rmse=rmse[i], prediction=selected["action"]),
                    allow_nan=False))
        report[method] = {k: summarize(v) for k, v in sorted(groups.items())}
        for k, m in report[method].items():
            print(method, k, m["n"], m["both_32px"], m["both_64px"], m["path_px"])
    atomic(folder / "predictions.jsonl", "\n".join(records) + "\n")
    atomic(folder / "metrics.json", json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
