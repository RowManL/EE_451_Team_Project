#!/usr/bin/env python3
"""Alpha sweep for communication-aware placement (selection on VALIDATION).

For each alpha:
  1. optimize_placement.py on PROFILING traces -> ownership_ca_a<alpha>.csv
  2. placement_cost.py on VALIDATION traces    -> predicted cost of that map
The size-balanced baseline is scored the same way. Output: one csv row per
policy plus the % change vs baseline, and the recommended alpha.

Selection rule (--select): the alpha with the lowest validation
  'critical'  : avg_critical_scanned_vectors (slowest-worker work), or
  'remote'    : avg_remote_requests, or
  'objective' : alpha-independent 50/50 normalized mix of the two.
Ties / tiny differences: prefer the smaller alpha (closer to load balance).
Evaluation-split queries are never touched here.

Example:
  python scripts/alpha_sweep.py \
    --profiling-traces artifacts/bigann10m/traces_profiling_np128.csv \
    --validation-traces artifacts/bigann10m/traces_validation_np128.csv \
    --metadata artifacts/bigann10m/list_metadata.csv \
    --baseline artifacts/bigann10m/ownership_3.csv --workers 3 \
    --alphas 0.1 0.3 0.5 0.7 0.9 --outdir artifacts/bigann10m/alpha_sweep
"""


import argparse, csv, json, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

def run(cmd):
    print("+", " ".join(map(str, cmd)))
    subprocess.run([str(c) for c in cmd], check = True)

def cost(args, ownership, out_json):
    cmd = [sys.executable, HERE / "placement_cost.py", "--traces", args.validation_traces,
            "--metadata", args.metadata, "--ownership", ownership,
            "--workers", args.workers, "--split", "validation", "--output", out_json]
    if args.manifest:
        cmd += ["--manifest", args.manifest]
    run(cmd)
    return json.loads(Path(out_json).read_text())

def main():
    p = argparse.ArgumentParser(description = __doc__, 
                                formatter_class = argparse.RawDescriptionHelpFormatter)
    p.add_argument("--profiling-traces", required = True)
    p.add_argument("--validation-traces", required = True)
    p.add_argument("--metadata", required = True)
    p.add_argument("--baseline", required = True, help = "size-balanced ownership CSV")
    p.add_argument("--workers", type = int, required = True)
    p.add_argument("--manifest")
    p.add_argument("--alphas", type = float, nargs = "+", default = [0.1, 0.3, 0.5, 0.7, 0.9])
    p.add_argument("--tolerance", type = float, default = 0.05)
    p.add_argument("--passes", type = int, default = 2)
    p.add_argument("--select", choices = ("critical", "remote", "objective"), default = "critical")
    p.add_argument("--outdir", required = True, type = Path)
    a = p.parse_args()
    a.outdir.mkdir(parents = True, exist_ok = True)

    rows = []
    base = cost(a, a.baseline, a.outdir / "cost_baseline_validation.json")
    rows.append({"policy": "size_balanced", "alpha": "", "ownership": a.baseline, **base})
    for alpha in a.alphas:
        tag = f"a{alpha:.2f}".replace(".", "p")
        own = a.outdir / f"ownership_ca_{tag}.csv"
        cmd = [sys.executable, HERE / "optimize_placement.py",
                "--traces", a.profiling_traces, "--metadata", a.metadata,
                "--ownership", a.baseline, "--output", own,
                "--report", a.outdir / f"optimize_{tag}.json",
                "--workers", a.workers, "--alpha", alpha,
                "--tolerance", a.tolerance, "--passes", a.passes]
        if a.manifest:
            cmd += ["--manifest", a.manifest]
        run(cmd)
        res = cost(a, own, a.outdir / f"cost_{tag}_validation.json")
        rows.append({"policy": "communication_aware", "alpha": alpha, "ownership": own, **res})

    keys = ["avg_remote_requests", "avg_fanout", "avg_critical_scanned_vectors",
            "cumulative_scan_imbalance", "storage_imbalance_ration"]
    b = rows[0]
    for r in rows:
        for k in keys:
            r[f"{k}_vs_base_pct"] = 100 * (r[k] / b[k] - 1) if b[k] else ""
        r["objective_5050"] = 0.5 * r["avg_remote_requests"] / b["avg_remote_requests"] \ 
            + 0.5 * r["avg_critical_scanned_vectors"] / b["avg_critical_scanned_vectors"]
        
    out = a.outdir / "alpha_sweep_validation.csv"
    cols = ["policy", "alpha", "ownership"] + keys + [f"{k}_vs_base_pct" for k in keys] + ["objective_5050"]
    with out.open("w", newline = "") as f:
        w = csv.DictWriter(f, fieldnames = cols, extrasaction = "ignore")
        w.writeheader(); w.writerows(rows)

    metric = {"critical": "avg_critical_scanned_vectors", "remote": "avg_remote_requests",
              "objective": "objective_5050"}[a.select]
    ca = sorted(rows[1:], key = lambda r: (round(r[metric], 6), r["alpha"]))
    best = ca[0]
    print("\npolicy                 alpha  remote/q  fanout  critical/q  storage  vs-base(critical)")
    for r in rows:
        al = f"{r['alpha']:.2f}" if r["alpha"] != "" else "  -  "
        print(f"{r['policy']:<20} {al:>5}  {r['avg_remote_requests']:8.3f}  {r['avg_fanout']:6.3f}  "
              f"{r['avg_critical_scanned_vectors']:10.1f}  {r['storage_imbalance_ratio']:8.4f}  "
              f"{r['avg_critical_scanned_vectors_vs_base_pct']:+7.2f}%")
    print(f"\nRecommended alpha (by validation {a.select}): {best['alpha']}  -> {best['ownership']}")
    print(f"Saved {out}")
    (a.outdir / "recommended_alpha.json").write_text(json.dumps(
        {"select": a.select, "alpha": best["alpha"], "ownership": str(best["ownership"])}, indent = 2))


if __name__ == "__main__":
    main()