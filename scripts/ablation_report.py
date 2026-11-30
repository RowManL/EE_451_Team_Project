"""
This script needs to be run after ablation_summary.py has ran to create a report in markdown.
It will contain the data of the ablation test to facilitate the report
- Script combines all ablation_summary.csv files into tables for report
- it gnerates a ablation_all.csv and ablation_report.md.
    .csv contain every row from every job
    .md makes a small "report" that contains tables for QPS per config with nproble and percentage vs the fllsystem
"""
import argparse, csv, os
from collections import defaultdict

ORDER = ["full", "no_lpt", "no_openmp", "no_ca", "random", "mpi_only"]
# what each step removes
BEING_REMOVED = {
    "full": "nothing: (referece model)", 
    "no_lpt": "LPT thread scheduling", 
    "no_openmp": "OpenMP threads", 
    "no_ca": "Communication-Aware placement", 
    "random": "size-aware placement too", 
    "mpi_only": "everything (only MPI is left)",
}

"""This function facilitates the creation of tables for the .md file
that needs to be created. It takes 2 arguments  the header and the body
"""
def table(header, body):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in body]
    return out + [""]

# Return float based on spec, or n/a if error
def f(x, spec):
    try:
        return format(float(x), spec)
    except (TypeError, ValueError):
        return "n/a"

def times(x):
    s = f(x, ".2f")
    return s if s == "n/a" else s + "x"

# MAIN FUNCTION
def main():
    #  parser 
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    ap.add_argument("summaries", nargs="+", help="ablation_summary.csv files")
    ap.add_argument("--outdir", default="documentation/ablation")
    a = ap.parse_args()
    # MAKE DIRECTORY IF DOESNT EXIST OR LEAVE IF EXIST
    os.makedirs(a.outdir, exist_ok=True)

    # PROCESS DATA 
    rows = []
    for path in a.summaries:
        with open(path, newline="") as fh:
            rows += list(csv.DictReader(fh))
    if not rows:
        raise SystemExit("No Rows Found")
    # CREATE COMBINED .CSV FILE
    with open(os.path.join(a.outdir, "ablation_all.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    # CREATE A MARDOWN
    jobs = defaultdict(list)
    for r in rows:
        jobs[(int(r["scale_m"] or 0), int(r["workers"]))].append(r)
    rank = {c: i for i, c in enumerate(ORDER)}

    md = ["# Ablation Results", "", "Full System = CA placement + OMP threads + LPT scheduling, "
           "one MPI worker per compute node. Each other config removes one component. "
           "QPS is mean ±  std over repetitions; '% vs full' < 0 means removing that component cost throughput.", ""]
    for(scale, w), rs in sorted(jobs.items()):
        nps = sorted({int(r["nprobe"]) for r in rs})
        cell = {(r["config"], int(r["nprobe"])): r for r in rs}
        cfgs = sorted({r["config"] for r in rs}, key=lambda c: rank.get(c,99))
        md += [f"## BigANN-{scale}M, {w} workers", ""]

        md += ["### throughput (QPS) and change vs full", ""]
        body = []
        for c in cfgs:
            row = [c]
            for n in nps:
                r = cell.get((c,n))
                row.append("-" if not r else
                           f"{f(r['qps_mean'],'.0f')} ± {f(r['qps_std'], '.0f')} ({f(r['qps_vs_full_pct'],'+.1f')}%)")
            body.append(row)
        md += table(["config"] + [f"nprobe {n}" for n in nps], body)

        # component contribution
        md += ["### What each component contributes", ""]
        body = []
        for c in cfgs:
            if c == "full":
                continue
            lost = [-float(cell[(c,n)]["qps_vs_full_pct"]) for n in nps 
                    if (c,n) in cell and cell[(c,n)]["qps_vs_full_pct"] not in ("", None)]
            body.append([c, BEING_REMOVED.get(c,""),f"{min(lost):.1f}% - {max(lost):.1f}%" if lost else "n/a"])
        md += table(["config", "removes", "QPS lost vs full (Range over nprobe)"], body)

        md += ["### Details Per Nprobe", ""]
        body = [[c,n,times(cell[(c,n)]["speedup_vs_serial"]),
                         f(cell[(c,n)]["recall_at_100"], ".4f"),
                         f(cell[(c,n)]["mean_remote"], ".2f"),
                         f(100 * float(cell[(c,n)]["frac_wait"]), ".1f") + "%",
                         f(cell[(c,n)]["worker_scan_imbalance"], ".3f")]
                         for n in nps for c in cfgs if (c,n) in cell]
        md += table(["config", "nprobe", "speedup vs serial", "Recall@100", "remote workers/query", "time_waiting","worker scan imbalance"], body)
        # check whether or not all implementations have the same recall
        same = all(len({round(float(cell[(c,n)]["recall_at_100"]), 6) for c in cfgs if (c,n) in cell}) == 1 for n in nps)
        md += [("Recall@100 is identical for every config at each nprobe: "
                    "components change speed but not results") if same else "**WARNING: Recall differes between configs. check placement and shards**", ""]
        # OUPUT INTO FOLSER
        with open(os.path.join(a.outdir, "ablation_report.md"), "w") as fh:
            fh.write("\n".join(md))
        print("\n".join(md))
        print(f"Saved {a.outdir}/ablation_report.md and {a.outdir}/ablation_all.csv")


if __name__ == "__main__":
    main()


"""
[c,n,times(cell[(c,n)]["speedup_vs_serial"]),
                         f(cell[(c,n)]["recall_at_100"], ".4f"),
                         f(cell[(c,n)]["mean_remote"], ".2f"),
                         f(100 * float(cell[(c,n)]["frac_wait"]), ".1f") + "%",
                         f(cell[(c,n)]["worker_can_imbalance"], ".3f")]
"""