#!/usr/bin/env python3
"""Ownership-map utilities (no Faiss needed; reads the CSVs create_ownership writes).

random : build the RANDOM-BALANCED baseline promised in the proposal.
    Lists are shuffled with a fixed seed and dealt round-robin, so each
    worker gets the same number of lists but ignores list size/access.
stats : storage imbalance (max/mean bytes), lists per worker, and how many
    lists differ between two ownership maps (e.g. size-balanced vs CA).

Examples
python scripts/ownership_tools.py random \
  --from artifacts/bigann10m/ownership_4.csv --workers 4 --seed 451 \
  --output artifacts/bigann10m/ownership_4_random.csv
python scripts/ownership_tools.py stats artifacts/bigann10m/ownership_4*.csv
"""

import argparse, csv, random, sys
from pathlib import Path

HEADER = ["list_id", "owner", "list_size", "encoded_bytes"]

def read(path):
    with open(path, newline = "") as f:
        r = csv.DictReader(f)
        if r.fieldnames != HEADER:
            sys.exit(f"ERROR {path}: expected header {','.join(HEADER)}")
        return [{k: int(v) for k, v in row.items()} for row in r]

def cmd_random(a):
    rows = read(a.src)
    order = [r["list_id"] for r in rows]
    random.Random(a.seed).shuffle(order)
    owner = {l: i % a.workers for i, l in enumerate(order)}
    a.output.parent.mkdir(parents = True, exist_ok = True)
    with a.output.open("w", newline = "") as f:
        f.write(",".join(HEADER) + "\n")
        for r in sorted(rows, key = lambda r: r["list_id"]):
            f.write(f"{r['list_id']}, {owner[r['list_id']]}, {r['list_size']}, {r['encoded_bytes']}\n")
    print(f"PASS: {len(rows)} lists dealt randomly to {a.workers} workers -> {a.output}")
    cmd_stats(argparse.Namespace(maps = [a.output]))

def cmd_stats(a):
    maps = {}
    for p in a.maps:
        rows = read(p)
        maps[p] = {r["list_id"]: r["owner"] for r in rows}
        w = max(r["owner"] for r in rows) + 1
        b = [0] * w 
        n = [0] * w
        v = [0] * w
        for r in rows:
            b[r["owner"]] += r["encoded_bytes"]
            n[r["owner"]] += 1
            v[r["owner"]] += r["list_size"]
        mean = sum(b) / w
        print(f"{p}\n workers={w} storage_imbalance(max/mean)={max(b)/mean:.4f} "
            f"vectors/worker={v} lists/worker={n}")
    paths = list(maps)
    for i in range(len(paths)):
        for j in range(i + 1, len(paths)):
            A, B = maps[paths[i]], maps[paths[j]]
            moved = sum(A[l] != B.get(l) for l in A)
            print(f" {Path(paths[i]).name} vs {Path(paths[j]).name}: "
                f"{moved}/{len(A)} lists have a different owner")

def main():
    ap = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest = "cmd", required = True)
    r = sub.add_parser("random")
    r.add_argument("--from", dest = "src", type = Path, required = True)
    r.add_argument("--workers", type = int, required = True)
    r.add_argument("--seed", type = int, default = 451)
    r.add_argument("--output", type = Path, required = True)
    s = sub.add_parser("stats")
    s.add_argument("maps", nargs = "+", type = Path)
    a = ap.parse_args()
    (cmd_random if a.cmd == "random" else cmd_stats)(a)

if __name__ == "__main__":
    main()