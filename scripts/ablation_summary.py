#!/usr/bin/env python3

""" 
THIS script is being called from the ablation slurm job automaticallt 
averages the reps do of each config and nproble and writes a row per pair

some metrics metrics are 
- qps_mean, qps_std    ---throughput
- qps_vs_full_pct      ---% change vs full
- speedup_vs_serial    ---compares agains 1 core serial 
- recall               --- must be identical regardles of config
- mean_remote          --- remore worker per query
- frac_wait            --- time waiting for workers
- worker_scan_inbalance --- mean over queries 

this script also verifies that no config changes results --> recall same regardles of config


"""
import argparse, csv, os, re, statistics
from collections import defaultdict

# REGEX to help us with file naming and data extraction
RID = re.compile(r"abl_(?P<cfg>.+)_np(?P<np>\d+)_r(?P<rep>\d+)")
# order of execution 
ORDER = ["full", "no_lpt", "no_openmp", "no_ca", "random", "mpi_only"] # test order

def worker_scan_imbalance(timing_csv):
    # Mean wueries of max/mean scan time across worker that were scanned
    per_q = defaultdict(list)
    with open(timing_csv, newline="") as f:
        for r in csv.DictReader(f):
            if int(r["selected_lists"]) > 0:
                per_q[r["query_id"]].append(float(r["scan_seconds"]))
    vals = [max(v) / statistics.mean(v) for v in per_q.values() if len(v) > 1 and statistics.mean(v) > 0]
    return statistics.mean(vals) if vals else ""

def serial_qps(path):
    out = {}
    if path and os.path.exists(path):
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                m = re.search(r"np(\d+)", r.get("run_id", ""))
                q = r.get("qps") or r.get("QPS")
                if m and q:
                    out[int(m.group(1))] = float(q)
    return out

def main():
    # PARSER
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", required=True, help="evaluate_distributed.py output")
    ap.add_argument("--timing-dir", help="folder with the *_timing.csv files")
    ap.add_argument("--serial-summary", help="evaluate.py output for the serial runs")
    ap.add_argument("--scale", type= int, default=0, help="dataset size in millions")
    ap.add_argument("--workers", type= int, default=0)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()

    # GROUP REPS
    groups = defaultdict(list)
    with open(a.summary, newline="") as f:
        for r in csv.DictReader(f):
            m = RID.match(r["run_id"])
            if not m:
                continue
            t = os.path.join(a.timing_dir or "", r["run_id"] + "_timing.csv")
            r["_imb"] = worker_scan_imbalance(t) if a.timing_dir and os.path.exists(t) else ""
            groups[(m["cfg"], int(m["np"]))].append(r)
    if not groups:
        raise SystemExit("No abl_* runs found in " + a.summary)
    # one row per (conf, nprobe)
    rows = []
    for (cfg, npb), rs in groups.items():
        qps = [float(r["qps"]) for r in rs]
        mean = lambda k: statistics.mean(float(r[k]) for r in rs)
        imb = [r["_imb"] for r in rs if r["_imb"] != ""]
        rows.append({
            "scale_m": a.scale, "workers": a.workers or rs[0]["workers"],
            "config": cfg, "nprobe": npb, "placement": rs[0]["placement"],
            "threads": rs[0]["threads"], "reps": len(rs),
            "qps_mean": statistics.mean(qps),
            "qps_std": statistics.stdev(qps) if len(qps) > 1 else 0.0,
            "recall_at_10":mean("recall_at_10"), "recall_at_100": mean("recall_at_100"),
            "mean_remote" : mean("mean_remote_participants"), "frac_wait": mean("frac_wait"),
            "worker_scan_imbalance": statistics.mean(imb) if imb else "",
        })
    #compare with system
    full = {r["nprobe"]: r["qps_mean"] for r in rows if r["config"] == "full"}
    ser = serial_qps(a.serial_summary)
    for r in rows:
        f, s = full.get(r["nprobe"]), ser.get(r["nprobe"])
        r["qps_vs_full_pct"] = 100 * (r["qps_mean"] / f -1) if f else ""
        r["speedup_vs_serial"] = r["qps_mean"] / s if s else ""
    rank = {c: i for i, c in enumerate(ORDER)}
    rows.sort(key=lambda r: (r["nprobe"], rank.get(r["config"], 99)))

    with open(a.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    # print table
    num = lambda x, s: format(x,s) if isinstance(x, float) else "  n/a"
    print(f"BigANN-{a.scale}M, W={rows[0]['workers']}")
    print(f"{'config':<10} {'np':>4} {'QPS':>16} {'vs full':>8} {'speedup':>8} {'r@100':>7} {'wrkImb':>6}")
    for r in rows:
        print(f"{r['config']:<10} {r['nprobe']:>4} {r['qps_mean']:>9.1f} ± {r['qps_std']:<5.1f}"
              f" {num(r['qps_vs_full_pct'],'+7.1f')}% {num(r['speedup_vs_serial'], '7.2f') + ('x' if r['speedup_vs_serial'] != '' else ' ')}"
              f" {r['recall_at_100']:>7.4f} {num(r['worker_scan_imbalance'], '6.3f')}")
    recall = defaultdict(set)
    for r in rows:
        recall[r["nprobe"]].add(round(r["recall_at_100"], 6))
    ok = all(len(v) == 1 for v in recall.values())
    print("\nRecall identical across configs:", "YES" if ok else "No -> check placements/shards!")
    print("Saved", a.output)


if __name__ == "__main__":
    main()