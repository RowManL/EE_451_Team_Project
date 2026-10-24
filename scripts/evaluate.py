#!/usr/bin/env python3
"""Evaluate raw IVF-PQ query records; all metrics are computed here.

One CSV row per query. Lists use semicolon-separated values. No extra packages.
"""

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

REQUIRED = {
    "run_id",
    "mode",
    "placement",
    "split",
    "manifest",
    "index",
    "query_id",
    "nprobe",
    "k",
    "threads",
    "ranks",
    "nodes",
    "batch_size",
    "run_elapsed_seconds",
    "query_seconds",
    "scan_seconds",
    "selected_lists",
    "result_ids",
    "result_distances",
}
KS = (10, 20, 50, 100)


def read_truth(path, groundtruth_format="auto"):
    """Read SIFT .ivecs or BigANN .ibin (IDs array followed by distances)."""
    import struct

    import numpy as np

    path = Path(path)
    fmt = groundtruth_format
    if fmt == "auto":
        fmt = "ivecs" if path.suffix.lower() == ".ivecs" else "ibin_ids_then_distances"
    if fmt == "ivecs":
        result = []
        with path.open("rb") as f:
            while header := f.read(4):
                if len(header) != 4:
                    raise ValueError("Truncated ivecs header")
                (width,) = struct.unpack("<i", header)
                if width < max(KS) or width > 10000:
                    raise ValueError(f"Invalid ground-truth width: {width}")
                payload = f.read(width * 4)
                if len(payload) != width * 4:
                    raise ValueError("Truncated ground-truth row")
                result.append(struct.unpack(f"<{width}i", payload))
        return result
    if fmt != "ibin_ids_then_distances":
        raise ValueError(f"Unsupported ground-truth format: {fmt}")
    with path.open("rb") as f:
        header = f.read(8)
    if len(header) != 8:
        raise ValueError("Truncated BigANN ground-truth header")
    rows, cols = struct.unpack("<II", header)
    if rows < 1 or cols < max(KS):
        raise ValueError(f"Invalid BigANN ground-truth shape: {rows} x {cols}")
    if path.stat().st_size != 8 + rows * cols * 8:
        raise ValueError("BigANN ground-truth size mismatch")
    truth = np.memmap(path, dtype="<u4", mode="r", offset=8, shape=(rows, cols))
    dists = np.memmap(
        path, dtype="<f4", mode="r", offset=8 + rows * cols * 4, shape=(rows, cols)
    )
    if not np.isfinite(dists).all() or np.any(np.diff(dists, axis=1) < -1e-3):
        raise ValueError("Invalid or unordered BigANN ground-truth distances")
    return truth


def ids(text):
    return [int(x) for x in text.split(";")] if text else []


def floats(text):
    return [float(x) for x in text.split(";")] if text else []


def load_manifest(path):
    with open(path, encoding="utf-8") as f:
        obj = json.load(f)
    splits = obj["query_splits"]
    all_ids = [
        i for split in ("profiling", "validation", "evaluation") for i in splits[split]
    ]
    if len(all_ids) != len(set(all_ids)) or set(all_ids) != set(range(len(all_ids))):
        raise ValueError("Manifest splits are not a disjoint partition")
    return {key: set(value) for key, value in splits.items()}, obj


def evaluate(paths, truth, splits):
    groups = defaultdict(list)
    for path in paths:
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if not REQUIRED.issubset(reader.fieldnames or []):
                raise ValueError(
                    f"{path}: missing columns {sorted(REQUIRED - set(reader.fieldnames or []))}"
                )
            for line, row in enumerate(reader, 2):
                where = f"{path}:{line}"
                qid = int(row["query_id"])
                split = row["split"]
                if split not in splits or qid not in splits[split] or qid >= len(truth):
                    raise ValueError(f"{where}: query ID not in declared split")
                pred = ids(row["result_ids"])
                dist = floats(row["result_distances"])
                k = int(row["k"])
                if (
                    k < max(KS)
                    or len(pred) < max(KS)
                    or len(pred) > k
                    or len(pred) != len(dist)
                ):
                    raise ValueError(f"{where}: invalid top-k predictions")
                if len(set(pred)) != len(pred) or any(x < 0 for x in pred):
                    raise ValueError(f"{where}: duplicate or invalid result IDs")
                if any(not math.isfinite(x) for x in dist):
                    raise ValueError(f"{where}: non-finite distances")
                if any(
                    (dist[i], pred[i]) > (dist[i + 1], pred[i + 1])
                    for i in range(len(pred) - 1)
                ):
                    raise ValueError(f"{where}: results not sorted by distance then ID")
                elapsed = float(row["query_seconds"])
                scan = float(row["scan_seconds"])
                if not (
                    math.isfinite(elapsed)
                    and math.isfinite(scan)
                    and 0 <= scan <= elapsed
                    and elapsed > 0
                ):
                    raise ValueError(f"{where}: invalid timing")
                levels = {
                    f"recall_at_{level}": len(
                        set(pred[:level]) & set(truth[qid][:level])
                    )
                    / level
                    for level in KS
                }
                fanout = None
                if row["mode"] == "serial":
                    fanout = 1 if ids(row["selected_lists"]) else 0
                run_seconds = float(row["run_elapsed_seconds"])
                if not math.isfinite(run_seconds) or run_seconds <= 0:
                    raise ValueError(f"{where}: invalid run elapsed time")
                group = tuple(
                    row[key]
                    for key in (
                        "run_id",
                        "mode",
                        "placement",
                        "split",
                        "manifest",
                        "index",
                        "nprobe",
                        "k",
                        "threads",
                        "ranks",
                        "nodes",
                        "batch_size",
                    )
                )
                groups[group].append((qid, elapsed, scan, levels, fanout, run_seconds))
    output = []
    for key, records in sorted(groups.items()):
        if len({r[0] for r in records}) != len(records):
            raise ValueError(f"Duplicate query IDs within run {key[0]}")
        data = dict(
            zip(
                (
                    "run_id",
                    "mode",
                    "placement",
                    "split",
                    "manifest",
                    "index",
                    "nprobe",
                    "k",
                    "threads",
                    "ranks",
                    "nodes",
                    "batch_size",
                ),
                key,
            )
        )
        data["count"] = len(records)
        if len({r[5] for r in records}) != 1:
            raise ValueError(f"Inconsistent run elapsed time in {key[0]}")
        data["elapsed_seconds"] = records[0][5]
        data["qps"] = len(records) / data["elapsed_seconds"]
        data["mean_latency_ms"] = 1000 * statistics.mean(r[1] for r in records)
        data["scan_seconds"] = sum(r[2] for r in records)
        for level in KS:
            data[f"recall_at_{level}"] = statistics.mean(
                r[3][f"recall_at_{level}"] for r in records
            )
        fanouts = [r[4] for r in records if r[4] is not None]
        data["mean_fanout"] = statistics.mean(fanouts) if fanouts else ""
        data["speedup"] = ""
        data["efficiency"] = ""
        output.append(data)
    for row in output:
        base = [
            b
            for b in output
            if b["mode"] == "serial"
            and b["split"] == row["split"]
            and b["count"] == row["count"]
            and b["nprobe"] == row["nprobe"]
            and b["k"] == row["k"]
            and b["index"] == row["index"]
            and b["manifest"] == row["manifest"]
            and b["batch_size"] == row["batch_size"]
        ]
        if len(base) == 1:
            row["speedup"] = row["qps"] / base[0]["qps"]
            row["efficiency"] = row["speedup"] / (
                int(row["ranks"]) * int(row["threads"])
            )
    return output


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, nargs="+", required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--groundtruth", type=Path, required=True)
    ap.add_argument(
        "--output", type=Path, default=Path("results/evaluation_summary.csv")
    )
    args = ap.parse_args()
    splits, manifest = load_manifest(args.manifest)
    fmt = manifest.get("groundtruth_format", "auto")
    output = evaluate(args.input, read_truth(args.groundtruth, fmt), splits)
    if not output:
        raise ValueError("No query records")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    for r in output:
        print(
            f"{r['run_id']} {r['mode']} {r['split']}: n={r['count']}, "
            f"R@10={r['recall_at_10']:.4f}, R@20={r['recall_at_20']:.4f}, "
            f"R@50={r['recall_at_50']:.4f}, R@100={r['recall_at_100']:.4f}, QPS={r['qps']:.2f}"
        )
    print(f"Saved {args.output}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        raise SystemExit(f"ERROR: {exc}") from exc
