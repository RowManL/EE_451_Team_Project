#!/usr/bin/env python3
"""Prepare BigANN 10M/100M datasets with reproducible query splits.

Supports BigANN ground truth stored as separate uint32 ID and float32 distance arrays.
The original ground-truth files are preserved without conversion.
"""

import argparse
import hashlib
import json
import struct
import urllib.request
from pathlib import Path

import numpy as np

BASE = "https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/"
DIM = 128
NQ = 10000


def fetch(url, path):
    if path.exists():
        print("Using existing", path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=120) as src, tmp.open("wb") as dst:
            while block := src.read(8 * 1024 * 1024):
                dst.write(block)
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def read_header(path):
    with path.open("rb") as f:
        b = f.read(8)
    if len(b) != 8:
        raise ValueError(f"Invalid header: {path}")
    return struct.unpack("<II", b)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def download_prefix(url, path, n):
    expected = 8 + n * DIM
    if path.exists():
        if path.stat().st_size != expected:
            raise ValueError(f"{path}: existing base prefix has incorrect size")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    req = urllib.request.Request(url, headers={"Range": f"bytes=0-{expected - 1}"})
    try:
        with urllib.request.urlopen(req, timeout=120) as src, tmp.open("wb") as dst:
            if src.status != 206:
                raise RuntimeError(
                    "Server ignored Range request; refusing full 1B download"
                )
            remaining = expected
            while remaining:
                block = src.read(min(8 * 1024 * 1024, remaining))
                if not block:
                    raise RuntimeError("Truncated range response")
                dst.write(block)
                remaining -= len(block)
        if tmp.stat().st_size != expected:
            raise RuntimeError("Incorrect downloaded base size")
        with tmp.open("r+b") as f:
            f.write(struct.pack("<II", n, DIM))
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def validate_groundtruth(path, expected_queries, database_size, min_neighbors=100):
    """Validate BigANN GT: header, all uint32 IDs, then all float32 distances."""
    rows, cols = read_header(path)
    if rows != expected_queries or cols < min_neighbors:
        raise ValueError(
            f"{path}: expected {expected_queries} queries and at least "
            f"{min_neighbors} neighbors, found {rows} x {cols}"
        )
    count = rows * cols
    expected_bytes = 8 + count * (4 + 4)
    if path.stat().st_size != expected_bytes:
        raise ValueError(
            f"{path}: expected {expected_bytes} bytes for separate uint32 IDs "
            f"and float32 distances, found {path.stat().st_size}"
        )
    ids = np.memmap(path, dtype="<u4", mode="r", offset=8, shape=(rows, cols))
    distances = np.memmap(
        path, dtype="<f4", mode="r", offset=8 + count * 4, shape=(rows, cols)
    )
    for start in range(0, rows, 512):
        block = ids[start : start + 512]
        dblock = distances[start : start + 512]
        if np.any(block >= database_size):
            raise ValueError(
                f"{path}: ground-truth ID outside database prefix {database_size:,}"
            )
        ordered = np.sort(block, axis=1)
        if np.any(ordered[:, 1:] == ordered[:, :-1]):
            raise ValueError(f"{path}: duplicate IDs in ground-truth row")
        if not np.isfinite(dblock).all() or np.any(dblock < 0):
            raise ValueError(f"{path}: invalid squared-L2 distances")
        if np.any(np.diff(dblock, axis=1) < -1e-3):
            raise ValueError(f"{path}: ground-truth distances are not sorted")
    print(f"Ground truth: {rows:,} queries, top-{cols}, uint32 IDs + float32 distances")
    return rows, cols


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--millions", type=int, choices=(10, 100, 200, 500), required=True)
    p.add_argument("--output-root", type=Path, default=Path("data"))
    p.add_argument(
        "--base", type=Path, help="Existing base .u8bin file (full 1B or subset)"
    )
    p.add_argument(
        "--download-base",
        action="store_true",
        help="Download only requested prefix via HTTP Range",
    )
    p.add_argument(
        "--skip-groundtruth", action="store_true", help="Skip downloading ground-truth"
    )
    p.add_argument("--seed", type=int, default=451)
    p.add_argument("--profile-fraction", type=float, default=0.2)
    p.add_argument("--validation-fraction", type=float, default=0.2)
    a = p.parse_args()
    if not (
        0 < a.profile_fraction < 1
        and 0 < a.validation_fraction < 1
        and a.profile_fraction + a.validation_fraction < 1
    ):
        p.error("Invalid split fractions")
    n = a.millions * 1_000_000
    out = a.output_root / f"bigann{a.millions}m"
    out.mkdir(parents=True, exist_ok=True)
    query = out / "query.public.10K.u8bin"
    gt = out / "groundtruth.public.10K.ibin"
    fetch(BASE + "bigann/query.public.10K.u8bin", query)
    if not a.skip_groundtruth:
        fetch(BASE + f"GT_{a.millions}M/bigann-{a.millions}M", gt)
    else:
        print("Skipping ground-truth download")
    base = a.base or out / f"base.{a.millions}M.u8bin"
    if a.download_base:
        if a.base:
            p.error("Choose either --base or --download-base")
        download_prefix(BASE + "bigann/base.1B.u8bin", base, n)
    if not base.is_file():
        p.error("Provide --base PATH or --download-base")
    bcount, bdim = read_header(base)
    qcount, qdim = read_header(query)
    if bdim != DIM or bcount < n or base.stat().st_size != 8 + bcount * DIM:
        raise ValueError("Invalid base u8bin header/size")
    if (qcount, qdim) != (NQ, DIM) or query.stat().st_size != 8 + NQ * DIM:
        raise ValueError("Invalid query u8bin header/size")
    if a.skip_groundtruth:
        gcount, gk = None, None
        print("Skipping ground-truth validation")
    else:
        gcount, gk = validate_groundtruth(gt, NQ, n)
    rng = np.random.default_rng(np.random.PCG64(a.seed))
    ids = rng.permutation(NQ)
    nprof = int(NQ * a.profile_fraction)
    nval = int(NQ * a.validation_fraction)
    splits = {
        "profiling": sorted(ids[:nprof].tolist()),
        "validation": sorted(ids[nprof : nprof + nval].tolist()),
        "evaluation": sorted(ids[nprof + nval :].tolist()),
    }
    manifest = {
        "dataset": f"BigANN-{a.millions}M",
        "seed": a.seed,
        "dimension": DIM,
        "metric": "squared_l2",
        "database_size": n,
        "base_format": "u8bin",
        "query_format": "u8bin",
        "groundtruth_format": "ibin_ids_then_distances",
        "groundtruth_id_dtype": "uint32",
        "groundtruth_distance_dtype": "float32",
        "groundtruth_shape": [gcount, gk],
        "base_path": str(base.resolve()),
        "query_path": str(query.resolve()),
        "groundtruth_path": str(gt.resolve()),
        "files": {
            "query": sha256(query),
            "groundtruth": None if a.skip_groundtruth else sha256(gt),
        },
        "query_splits": splits,
        "id_definition": "original zero-based row IDs",
    }
    target = out / "preparation.json"
    encoded = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    if target.exists() and target.read_text() != encoded:
        raise ValueError("Existing preparation.json differs; use a new directory")
    target.write_text(encoded)
    print(
        f"PASS: BigANN-{a.millions}M, {n:,} vectors, {NQ:,} queries, GT@{gk} (uint32 IDs + float32 distances)"
    )
    print("Splits:", {k: len(v) for k, v in splits.items()})
    print("Saved:", target)


if __name__ == "__main__":
    main()
