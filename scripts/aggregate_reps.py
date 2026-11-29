"""This scriopt aims to help out do the agerage some repeated runs from the evaluate_distributed.py

Here we group rows bu placement, mode, workers, threads and nprobe averaging qps/ latency over reps
IMPORTANT: Recall sould be identical across the repetitions. we will report the min or max for confimrmation

"""

import argparse, csv, statistics
from collections import defaultdict

par = argparse.ArgumentParser(description=__doc__)
par.add_argument("summary"); par.add_argument("--output", required=True)
arg = par.parse_args()
groups = defaultdict(list)
with open(arg.summary, newline="") as f:
    for row in csv.DictReader(f):
        groups[(row["placement"], row["mode"], row["workers"], row["threads"], int(row["nprobe"]))].append(row)
out = []
for (pl, mode,w, t, npb), rs in sorted(groups.items(), key=lambda kv: (kv[0][4], kv[0][3], kv[0][0])):
    qps = [float(r["qps"]) for r in rs]
    r100 = [float(r["recall_at_100"]) for r in rs]
    out.append({
        "placement": pl, "mode": mode, "workers": w, "threads": t, "nprobe": npb,
        "reps": len(rs), "qps_mean": statistics.mean(qps), "qps_std": statistics.stdev(qps) if len(qps) > 1 else 0.0,
        "recall_at_10": statistics.mean(float(r["mean_fanout"]) for r in rs),
        "recall_at_100": statistics.mean(r100),
        "Recall_at_100_range": max(r100) - min(r100),
        "mean_fanout": statistics.mean(float(r["mean_fanout"]) for r in rs),
        "mean_remote": statistics.mean(float(r["mean_remote_participants"]) for r in rs),
        "p99_ms": statistics.mean(float(r["p99_latency_ms"]) for r in rs)})
base = {(o["mode"], o["workers"],o["threads"],o["nprobe"]): o["qps_mean"] for o in out if o["placement"] == "size_balanced"}
for o in out:
    b = base.get((o["mode"], o["workers"], o["threads"], o["nprobe"]))
    o["qps_gain_vs_size_balanced_pct"] = 100 * (o["qps_mean"] / b-1) if b else ""
with open(arg.output, "w", newline="") as fd:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
for o in out:
    g = o["qps_gain_vs_size_balanced_pct"]
    print(f"{o["placement"]:<20} t={o["threads"]} np={o["nprobe"]:>4} reps={o["reps"]} "
          f"QPS={o["qps_mean"]:.1f}±{o["qps_std"]:.1f} R@10={o["recall_at_10"]:>.4f} "
          f"R@100={o["recall_at_100"]:>.4f} (range {o["recall_at_100_range"]:.1e})"
          + (f" gain={g:+.2f}%" if g!="" else ""))
print("Saved", arg.output)
