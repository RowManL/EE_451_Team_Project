#!/usr/bin/env python3
"""Download, load, validate, and prepare SIFT1M.

Run after setup.sh: .venv/bin/python prepare_data.py
Existing archive: .venv/bin/python prepare_data.py --archive /path/to/sift.tar.gz
Existing extracted files: use --data-dir /path/to/sift

Outputs: the four original data files and one preparation.json containing
file hashes and disjoint profiling/validation/evaluation query IDs.
Original database and query IDs remain zero-based file row numbers.
"""

import argparse
import hashlib
import json
import shutil
import struct
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path, PurePosixPath

try:
    import numpy as np
except ImportError:
    sys.exit(
        "NumPy is missing. Run bash setup.sh, then use .venv/bin/python prepare_data.py"
    )

DEFAULT_URL = "ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz"
SPECS = {
    "sift_learn.fvecs": (100_000, 128, "float"),
    "sift_base.fvecs": (1_000_000, 128, "float"),
    "sift_query.fvecs": (10_000, 128, "float"),
    "sift_groundtruth.ivecs": (10_000, 100, "int"),
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def download(url, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(".part")
    try:
        print(f"Downloading {url}", flush=True)
        with (
            urllib.request.urlopen(url, timeout=60) as source,
            partial.open("wb") as target,
        ):
            count, next_report = 0, 16 * 1024 * 1024
            while block := source.read(1024 * 1024):
                target.write(block)
                count += len(block)
                if count >= next_report:
                    print(f"Downloaded {count // (1024 * 1024)} MiB", flush=True)
                    next_report += 16 * 1024 * 1024
        partial.replace(destination)
    except Exception as exc:
        partial.unlink(missing_ok=True)
        raise RuntimeError(
            f"Download failed: {exc}. Use --archive /path/to/sift.tar.gz "
            "for a downloaded copy, or --url URL for another source."
        ) from exc


def extract_archive(archive, data_dir):
    data_dir = Path(data_dir)
    data_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sift-", dir=data_dir.parent) as temp:
        temp = Path(temp)
        found = set()
        with tarfile.open(archive, "r:gz") as tar:
            for member in tar:
                name = PurePosixPath(member.name).name
                if name not in SPECS:
                    continue
                rows, dim, _ = SPECS[name]
                if (
                    not member.isfile()
                    or name in found
                    or member.size != rows * (dim + 1) * 4
                ):
                    raise ValueError(
                        f"invalid, duplicate, or incorrectly sized archive file: {name}"
                    )
                found.add(name)
                source = tar.extractfile(member)
                if source is None:
                    raise ValueError(f"cannot read {name}")
                with source, (temp / name).open("wb") as target:
                    shutil.copyfileobj(source, target, 1024 * 1024)
        if found != set(SPECS):
            raise ValueError(f"archive is missing {sorted(set(SPECS) - found)}")
        for name in SPECS:
            existing = data_dir / name
            if existing.exists() and sha256(existing) != sha256(temp / name):
                raise ValueError(
                    f"{existing} differs from the archive; use a new --data-dir"
                )
        data_dir.mkdir(parents=True, exist_ok=True)
        for name in SPECS:
            if not (data_dir / name).exists():
                (temp / name).replace(data_dir / name)


def read_vecs(path, kind="float"):
    """Memory-map fvecs/ivecs without copying the full dataset into RAM."""
    path = Path(path)
    with path.open("rb") as stream:
        header = stream.read(4)
    if len(header) != 4:
        raise ValueError(f"{path.name}: empty or truncated header")
    dim = struct.unpack("<i", header)[0]
    if not 0 < dim <= 65536:
        raise ValueError(f"{path.name}: invalid dimension {dim}")
    size, stride = path.stat().st_size, 4 * (dim + 1)
    if size % stride:
        raise ValueError(f"{path.name}: incomplete row")
    raw = np.memmap(path, dtype="<i4", mode="r", shape=(size // stride, dim + 1))
    if not np.all(raw[:, 0] == dim):
        raise ValueError(f"{path.name}: inconsistent row dimensions")
    if kind not in ("float", "int"):
        raise ValueError("kind must be float or int")
    return raw[:, 1:].view("<f4") if kind == "float" else raw[:, 1:]


def load_dataset(data_dir):
    """Return memory-mapped arrays keyed by the original four filenames."""
    arrays = {}
    for name, (rows, dim, kind) in SPECS.items():
        values = read_vecs(Path(data_dir) / name, kind)
        if values.shape != (rows, dim):
            raise ValueError(f"{name}: expected {(rows, dim)}, got {values.shape}")
        arrays[name] = values
    return arrays


def validate_dataset(data_dir, arrays):
    metadata = {}
    base_count = len(arrays["sift_base.fvecs"])
    for name, values in arrays.items():
        print(f"Checking {name}: {values.shape[0]:,} x {values.shape[1]}", flush=True)
        for start in range(0, len(values), 8192):
            block = values[start : start + 8192]
            if SPECS[name][2] == "float":
                if not np.isfinite(block).all():
                    raise ValueError(f"{name}: NaN or infinity")
            else:
                if np.any(block < 0) or np.any(block >= base_count):
                    raise ValueError(f"{name}: ground-truth ID out of range")
                ordered = np.sort(block, axis=1)
                if np.any(ordered[:, 1:] == ordered[:, :-1]):
                    raise ValueError(f"{name}: duplicate neighbor IDs")
        metadata[name] = {
            "shape": list(values.shape),
            "sha256": sha256(Path(data_dir) / name),
        }
    if len(arrays["sift_query.fvecs"]) != len(arrays["sift_groundtruth.ivecs"]):
        raise ValueError("query and ground-truth row counts differ")
    return metadata


def make_splits(count, seed, profile_fraction, validation_fraction):
    if seed < 0:
        raise ValueError("seed must be nonnegative")
    if not (
        0 < profile_fraction < 1
        and 0 < validation_fraction < 1
        and profile_fraction + validation_fraction < 1
    ):
        raise ValueError("split fractions must be positive and sum to less than one")
    a, b = int(count * profile_fraction), int(count * validation_fraction)
    if min(a, b, count - a - b) < 1:
        raise ValueError("each query split must be nonempty")
    ids = np.random.Generator(np.random.PCG64(seed)).permutation(count)
    return {
        "profiling": sorted(ids[:a].tolist()),
        "validation": sorted(ids[a : a + b].tolist()),
        "evaluation": sorted(ids[a + b :].tolist()),
    }


def load_query_batch(arrays, query_ids):
    """Select matching queries and ground truth; keep the original ID order."""
    ids = np.asarray(query_ids)
    if (
        ids.ndim != 1
        or (ids.size and ids.dtype.kind not in "iu")
        or np.any(ids < 0)
        or np.any(ids >= len(arrays["sift_query.fvecs"]))
    ):
        raise ValueError("invalid query IDs")
    ids = ids.astype(np.int64, copy=False)
    return {
        "query_ids": ids,
        "queries": np.ascontiguousarray(arrays["sift_query.fvecs"][ids]),
        "groundtruth": np.ascontiguousarray(arrays["sift_groundtruth.ivecs"][ids]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=Path(__file__).resolve().parent / "data/sift1m"
    )
    parser.add_argument(
        "--archive", type=Path, help="existing sift.tar.gz; skips downloading"
    )
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--seed", type=int, default=451)
    parser.add_argument("--profile-fraction", type=float, default=0.2)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    args = parser.parse_args()
    # Reject bad split settings before downloading anything.
    make_splits(
        SPECS["sift_query.fvecs"][0],
        args.seed,
        args.profile_fraction,
        args.validation_fraction,
    )
    if args.archive:
        extract_archive(args.archive, args.data_dir)
    elif not all((args.data_dir / name).is_file() for name in SPECS):
        archive = args.data_dir.parent / "sift.tar.gz"
        if not archive.is_file():
            download(args.url, archive)
        extract_archive(archive, args.data_dir)
    arrays = load_dataset(args.data_dir)
    files = validate_dataset(args.data_dir, arrays)
    splits = make_splits(
        len(arrays["sift_query.fvecs"]),
        args.seed,
        args.profile_fraction,
        args.validation_fraction,
    )
    manifest = {
        "dataset": "SIFT1M",
        "seed": args.seed,
        "profile_fraction": args.profile_fraction,
        "validation_fraction": args.validation_fraction,
        "files": files,
        "query_splits": splits,
        "id_definition": "original zero-based file row; query and ground-truth IDs align",
        "groundtruth_scope": "full unchanged SIFT1M database",
    }
    output = args.data_dir / "preparation.json"
    content = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    if output.exists() and output.read_text() != content:
        raise ValueError(
            f"{output} differs from this preparation; use a new --data-dir"
        )
    output.write_text(content)
    sample = load_query_batch(arrays, splits["profiling"][:1])
    print("Query split sizes:", {k: len(v) for k, v in splits.items()})
    print(
        "Sample query ID:",
        int(sample["query_ids"][0]),
        "ground-truth top 10:",
        sample["groundtruth"][0, :10].tolist(),
    )
    print(f"Data loading and preparation: PASS\nSaved {output}")
    print(
        "For a reduced database, recompute exact ground truth before measuring recall."
    )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, tarfile.TarError) as exc:
        sys.exit(f"ERROR: {exc}")
