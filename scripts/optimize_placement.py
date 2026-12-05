#!/usr/bin/env python3
"""Greedy communication/critical-scan placement optimizer for IVF-PQ lists.

Inputs: query_id,nprobe,list_ids traces; list_id,list_size,encoded_bytes metadata;
list_id,owner,list_size,encoded_bytes ownership. No Faiss dependency.
"""
import argparse
import bisect
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path


def read_rows(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def load_inputs(args):
    meta_rows = read_rows(args.metadata)
    if not meta_rows:
        raise ValueError('Empty list metadata')
    meta = {}
    for r in meta_rows:
        lid = int(r['list_id'])
        if lid in meta:
            raise ValueError('Duplicate list metadata ID')
        n, b = int(r['list_size']), int(r['encoded_bytes'])
        if n < 0 or b < 0:
            raise ValueError('Negative list size/bytes')
        meta[lid] = (n, b)
    if set(meta) != set(range(len(meta))):
        raise ValueError('List IDs must be contiguous from zero')
    rows = read_rows(args.ownership)
    owners = [-1] * len(meta)
    for r in rows:
        lid, owner = int(r['list_id']), int(r['owner'])
        if lid not in meta or owners[lid] != -1 or not 0 <= owner < args.workers:
            raise ValueError('Invalid ownership row')
        if 'list_size' in r and r['list_size'] and int(r['list_size']) != meta[lid][0]:
            raise ValueError('Ownership list size mismatch')
        if 'encoded_bytes' in r and r['encoded_bytes'] and int(r['encoded_bytes']) != meta[lid][1]:
            raise ValueError('Ownership encoded bytes mismatch')
        owners[lid] = owner
    if -1 in owners:
        raise ValueError('Missing list ownership')
    traces = []
    qids = set()
    for r in read_rows(args.traces):
        qid = int(r['query_id'])
        ids = [int(x) for x in r['list_ids'].split(';') if x]
        if qid in qids or not ids or len(ids) != len(set(ids)):
            raise ValueError('Duplicate query or invalid selected lists')
        if 'nprobe' in r and r['nprobe'] and int(r['nprobe']) != len(ids):
            raise ValueError('nprobe mismatch')
        if any(lid not in meta for lid in ids):
            raise ValueError('Out-of-range IVF list')
        qids.add(qid)
        traces.append(ids)
    if not traces:
        raise ValueError('No traces')
    if args.manifest:
        splits = json.loads(Path(args.manifest).read_text())['query_splits']
        if qids != set(map(int, splits['profiling'])):
            raise ValueError('Trace query IDs do not match complete profiling split')
    return meta, owners, traces


class Objective:
    def __init__(self, meta, owners, traces, workers, alpha):
        self.meta, self.owners, self.traces = meta, owners, traces
        self.workers, self.alpha = workers, alpha
        self.incidence = [[] for _ in owners]
        for q, ids in enumerate(traces):
            for lid in ids:
                self.incidence[lid].append(q)
        self.sizes = [meta[i][0] for i in range(len(meta))]
        self.bytes = [meta[i][1] for i in range(len(meta))]
        self.storage = [0] * workers
        for i, w in enumerate(owners):
            self.storage[w] += self.bytes[i]
        self.qloads = [[0] * workers for _ in traces]
        self.qcounts = [[0] * workers for _ in traces]
        for q, ids in enumerate(traces):
            for lid in ids:
                w = owners[lid]
                self.qloads[q][w] += self.sizes[lid]
                self.qcounts[q][w] += 1
        self.base_remote = sum(sum(x > 0 for x in c[1:]) for c in self.qcounts)
        self.base_critical = sum(max(load) for load in self.qloads)
        self.remote = self.base_remote
        self.critical = self.base_critical
        self.den_remote = max(self.base_remote, 1)
        self.den_critical = max(self.base_critical, 1)

    def score(self, remote=None, critical=None):
        r = self.remote if remote is None else remote
        c = self.critical if critical is None else critical
        return self.alpha * r / self.den_remote + (1-self.alpha) * c / self.den_critical

    def delta(self, changes):
        affected = set()
        for lid in changes:
            affected.update(self.incidence[lid])
        dr, dc = 0, 0
        for q in affected:
            counts = self.qcounts[q].copy()
            loads = self.qloads[q].copy()
            old_remote = sum(v > 0 for v in counts[1:])
            old_critical = max(loads)
            for lid, target in changes.items():
                if q not in self.incidence_set[lid]:
                    continue
                old = self.owners[lid]
                if old == target:
                    continue
                counts[old] -= 1
                counts[target] += 1
                loads[old] -= self.sizes[lid]
                loads[target] += self.sizes[lid]
            dr += sum(v > 0 for v in counts[1:]) - old_remote
            dc += max(loads) - old_critical
        return dr, dc, affected

    def apply(self, changes, dr, dc, affected):
        for lid, target in changes.items():
            old = self.owners[lid]
            if old == target:
                continue
            self.storage[old] -= self.bytes[lid]
            self.storage[target] += self.bytes[lid]
            self.owners[lid] = target
        for q in affected:
            counts = [0] * self.workers
            loads = [0] * self.workers
            for lid in self.traces[q]:
                w = self.owners[lid]
                counts[w] += 1
                loads[w] += self.sizes[lid]
            self.qcounts[q], self.qloads[q] = counts, loads
        self.remote += dr
        self.critical += dc


def optimize(args):
    meta, owners, traces = load_inputs(args)
    model = Objective(meta, owners, traces, args.workers, args.alpha)
    # Precompute query membership sets to make delta evaluation efficient.
    model.incidence_set = [set(qs) for qs in model.incidence]
    avg_bytes = sum(model.bytes) / args.workers
    max_bytes = (1 + args.tolerance) * avg_bytes
    if max(model.storage) > max_bytes + 1e-6:
        raise ValueError('Initial ownership violates storage tolerance')
    baseline = model.score()
    rng = random.Random(args.seed)
    order = list(range(len(owners)))
    accepted = 0
    history = []
    size_order = sorted((model.bytes[i], i) for i in range(len(owners)))
    for epoch in range(args.passes):
        rng.shuffle(order)
        improved = 0
        for lid in order:
            if not model.incidence[lid]:
                continue
            source = model.owners[lid]
            best = None
            best_gain = args.min_gain
            # Single-list moves.
            for target in range(args.workers):
                if target == source or model.storage[target] + model.bytes[lid] > max_bytes:
                    continue
                changes = {lid: target}
                dr, dc, affected = model.delta(changes)
                gain = model.score() - model.score(model.remote + dr, model.critical + dc)
                if gain > best_gain:
                    best_gain, best = gain, (changes, dr, dc, affected)
            # Swaps with nearby-size lists on other workers. Avoid O(nlist^2).
            if args.swap_candidates > 0:
                candidates = []
                pos = bisect.bisect_left(size_order, (model.bytes[lid], -1))
                # Bounded neighborhood in sorted encoded sizes, not all IVF lists.
                left, right = pos - 1, pos
                inspected = 0
                while (len(candidates) < args.swap_candidates and inspected < max(64, args.swap_candidates * 32)
                       and (left >= 0 or right < len(size_order))):
                    inspected += 1
                    if left < 0:
                        _, other = size_order[right]; right += 1
                    elif right >= len(size_order):
                        _, other = size_order[left]; left -= 1
                    elif abs(size_order[left][0] - model.bytes[lid]) <= abs(size_order[right][0] - model.bytes[lid]):
                        _, other = size_order[left]; left -= 1
                    else:
                        _, other = size_order[right]; right += 1
                    if other == lid or model.owners[other] == source or not model.incidence[other]:
                        continue
                    target = model.owners[other]
                    if (model.storage[source] - model.bytes[lid] + model.bytes[other] > max_bytes or
                        model.storage[target] - model.bytes[other] + model.bytes[lid] > max_bytes):
                        continue
                    candidates.append(other)
                for other in candidates:
                    changes = {lid: model.owners[other], other: source}
                    dr, dc, affected = model.delta(changes)
                    gain = model.score() - model.score(model.remote + dr, model.critical + dc)
                    if gain > best_gain:
                        best_gain, best = gain, (changes, dr, dc, affected)
            if best:
                model.apply(*best)
                improved += 1
                accepted += 1
        history.append({'pass': epoch+1, 'accepted': improved, 'objective': model.score()})
        print(f'pass {epoch+1}: accepted={improved}, objective={model.score():.8f}')
        if improved == 0:
            break
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, 'w', newline='', encoding='utf-8') as f:
        # writer = csv.writer(f)
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(['list_id','owner','list_size','encoded_bytes'])
        for lid, owner in enumerate(model.owners):
            writer.writerow([lid, owner, *meta[lid]])
    summary = {
        'queries': len(traces), 'lists': len(meta), 'workers': args.workers,
        'alpha': args.alpha, 'storage_tolerance': args.tolerance,
        'baseline_remote_per_query': model.base_remote / len(traces),
        'optimized_remote_per_query': model.remote / len(traces),
        'baseline_critical_vectors_per_query': model.base_critical / len(traces),
        'optimized_critical_vectors_per_query': model.critical / len(traces),
        'baseline_objective': baseline, 'optimized_objective': model.score(),
        'storage_imbalance': max(model.storage) / avg_bytes,
        'accepted_changes': accepted, 'history': history,
    }
    report = Path(args.report) if args.report else Path(args.output).with_suffix('.json')
    report.write_text(json.dumps(summary, indent=2) + '\n')
    print(f"PASS: objective {baseline:.6f} -> {model.score():.6f}; "
          f"remote {summary['baseline_remote_per_query']:.3f} -> {summary['optimized_remote_per_query']:.3f}; "
          f"critical {summary['baseline_critical_vectors_per_query']:.1f} -> "
          f"{summary['optimized_critical_vectors_per_query']:.1f}")
    print(f'Ownership: {args.output}\nReport: {report}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--traces', required=True)
    p.add_argument('--metadata', required=True)
    p.add_argument('--ownership', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--report')
    p.add_argument('--manifest')
    p.add_argument('--workers', type=int, required=True)
    p.add_argument('--alpha', type=float, default=0.5)
    p.add_argument('--tolerance', type=float, default=0.05)
    p.add_argument('--passes', type=int, default=2)
    p.add_argument('--swap-candidates', type=int, default=4)
    p.add_argument('--seed', type=int, default=451)
    p.add_argument('--min-gain', type=float, default=1e-10)
    args = p.parse_args()
    if args.workers < 2 or not 0 <= args.alpha <= 1 or args.tolerance < 0 or args.passes < 1 or args.swap_candidates < 0:
        p.error('Invalid workers, alpha, tolerance, passes or swap-candidates')
    optimize(args)


if __name__ == '__main__':
    main()
