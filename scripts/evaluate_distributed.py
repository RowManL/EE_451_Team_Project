"""
The purpose of this script is to help us give a summary of the reacall
and perdomance for the distributed_search CSVs for both thehybrid system and 
the MPI one.

This part of the next-step scrips that we have describd in the project presentation.

It tries to answe the question: does parallelization and move IVF list between workers change the search results?

refer to http://corpus-texmex.irisa.fr/ for some infomation regarding .ivecs and ground truth

"""
# Import to do evaluation
import argparse, csv, json, math, statistics, struct, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

# Some parameters needed in calculations 
KS = (10, 20, 50, 100)
NEEDEDPARAM = {"run_id", "mode", "placement", "split", "query_id", "nprobe", "k", "workers",
               "threads", "elapsed_seconds", "route_seconds", "local_scan_seconds", "remote_wait_seconds",
               "merge_seconds","fanout", "remote_participants", "result_ids"}

GROUP = ("run_id", "mode", "placement", "split", "nprobe", "k", "workers", "threads")

""" 
Read the groundtruth given by the path and the format. 
it automatically sets the format to auto but could be replaced with
provided one via CLI. 

we need to loadthis ground truth information in order to do thecalculation for recall

"""
def read_truth(path, tformat="auto"):
    path = Path(path)
    tformat = (tformat or "auto").lower()
    if tformat == "auto":
        if(path.suffix.lower() == ".ivecs"):
            tformat = "ivecs"
        else:
            tformat = "ibin_ids_then_distances" # sometimes called this in FAISS/ScaNN
    if tformat == "ivecs":
        rawIn = np.fromfile(path, dtype="<i4") # SIFT and other vector db use floating point 32bit array (little endian 4 byte)
        width = int(rawIn[0])
        return rawIn.reshape(-1, width + 1)[:, 1:] # returns bidimentiola matrix containing the ID fronearest neighbor for each query
    with path.open("rb") as f:
        rows, cols = struct.unpack("II", f.read(8))
    if path.stat().st_size < 8 + rows * cols * 4:
        sys.exit(f"Error {path}: header says {rows}x{cols} but file too small "
                 f"(use .ivecs for SIFT, .ibin for BigANN)")
    return np.memmap(path,dtype="<u4", mode="r", offset=8, shape=(rows,cols))

"""
Caluclate the percentile given p and a set of values such as p50 or p90
- it orders the values firstm then it calculates index using the ceiling and puts it 
within the limits of the list
"""
def calc_percentile(values, p):
    s = sorted(values)
    idx = min(len(s) - 1, max(0,math.ceil(p / 100 * len(s))) -1) # search index within bounds
    return s[idx]

"""Reads the file more specificallythe rows given the file"""
def load_rows(paths):
    for path in paths:
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            missingParam = NEEDEDPARAM - set(reader.fieldnames or [])
            if missingParam:
                sys.exit(f"Error {path}: missing come columns --> {sorted(missingParam)}")
            for row in reader:
                yield path, row

"""
Creates summary based on the ground truth and the provided results
"""
def summarize(paths, truth):
    groups = defaultdict(list)
    for path, r, in load_rows(paths):
        qid = int(r["query_id"])
        pred = [int(x) for x in r["result_ids"].split(";") if x] # lambda funct
        if qid >= len(truth):
            sys.exit(f"Error {path}: query {qid}, outside ground truth")
        gt = truth[qid]
        rec = {f"recall_at_{k}": len(set(pred[:k]) & set(int(x) for x in gt[:k])) / k for k in KS if len(pred) >= k}
        groups[tuple(r[g] for g in GROUP)].append({
            "qid": qid, "elapsed":float(r["elapsed_seconds"]),"route": float(r["route_seconds"]),
            "local": float(r["local_scan_seconds"]), "wait": float(r["remote_wait_seconds"]), "merge": float(r["merge_seconds"]),
            "fanout": int(r["fanout"]), "remote": int(r["remote_participants"]), **rec})
    out = []
    for key, recs in sorted(groups.items()):
        if len({x["qid"] for x in recs}) != len(recs):
            sys.exit(f"Error: duplicate query IDs in run {key[0]}")
        d = dict(zip(GROUP,key))
        total = sum(x["elapsed"] for x in recs)
        lat = [1000 * x["elapsed"] for x in recs]
        d.update(count=len(recs), total_query_seconds=total,qps=len(recs) / total, mean_latency_ms=statistics.mean(lat),
                 p50_latency_ms=calc_percentile(lat,50), p95_latency_ms=calc_percentile(lat,95),p99_latency_ms=calc_percentile(lat,99))
        for k in KS:
            vals = [x[f"recall_at_{k}"] for x in recs if f"recall_at_{k}" in x]
            d[f"recall_at_{k}"] = statistics.mean(vals) if vals else ""
        d["mean_fanout"] = statistics.mean(x["fanout"] for x in recs)
        d["mean_remote_participants"] = statistics.mean(x["remote"] for x in recs)
        for part in ("route", "local", "wait", "merge"):
            d[f"frac_{part}"] = sum(x[part] for x in recs) / total
        d["qps_gain_vs_baseline_pct"] = "" 
        out.append(d)
    return out

def add_gains(rows, baseline):
    match = ("mode", "split", "nprobe", "k", "workers", "threads", "count")
    for r in rows:
        if r["placement"] == baseline:
            continue
        base = [b for b in rows if b["placement"] == baseline and all(b[m] for m in match)]
        if len(base) == 1:
            r["qps_gain_vs_baseline_pct"] = 100 * (r["qps"] / base[0]["qps"] - 1)

def check_identical(p1, p2):
    def ids(path):
        with open(path, newline="", encoding="utf-8") as f:
            return {int(r["query_id"]): r["result_ids"] for r in csv.DictReader(f)}
    P1, P2 = ids(p1), ids(p2)
    common = P1.keys() & P2.keys()
    diff = [q for q in common if P1[q] != P2[q]]
    print(f"{len(common)} common queries, {len(diff)} with different top-k IDs")
    if diff:
        print("first differing query IDs:", sorted(diff)[:10])
    return not diff

    

def main():
    # Parse CLI arguments
    ap = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    # paths for input 
    ap.add_argument("--input", nargs="+",type=Path)
    ap.add_argument("--groundtruth", type=Path)
    # other
    ap.add_argument("--manifest", type=Path, help="preparation.json for ground format")
    ap.add_argument("--baseline-placement", default="size_balanced") #See presentation slide for default
    ap.add_argument("--output", type=Path, default=Path("results/distributed_summary.csv"))
    ap.add_argument("--check-identical", nargs=2, type=Path, metavar=("A","B"))

    a = ap.parse_args()
    # exit if not check identical is provided
    if(a.check_identical):
        sys.exit(0 if check_identical(*a.check_identical) else 1)
    # Make sure users provide both imput file and the ground truth
    # else throw error to user
    if (not a.input or not a.groundtruth):
        ap.error("--input and --groundtruth are required to evaluate distrubuted")
    # handle manifest
    manifestFormat = "auto"
    if(a.manifest):
        manifestFormat = json.loads(a.manifest.read_text()).get("groundtruth_format", "auto")
    # Extract row format from manifest & write into output file
    rows = summarize(a.input, read_truth(a.groundtruth, manifestFormat))
    add_gains(rows, a.baseline_placement)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("w", newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    # apply gain to each row
    for r in rows:
        gain = r["qps_gain_vs_baseline_pct"]
        gain = f", gain={gain:+.2f}%" if gain != "" else ""
        # print info
        print(f"{r['run_id']:<32} {r['placement']:<14} np={r['nprobe']:>4} "
              f"t={r['threads']} QPS={r['qps']:.1f} R@10={r['recall_at_10']:.4f} "
              f"R@100={r['recall_at_100']:.4f} fanout={r['mean_fanout']:.2f} "
              f"p99={r['p99_latency_ms']:.2f}ms{gain}")
    print(f"Saved {a.output}")

    
if __name__ == "__main__":
    main()