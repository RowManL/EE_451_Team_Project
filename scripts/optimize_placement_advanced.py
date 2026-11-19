#!/usr/bin/env python3
"""Experimental workload-hypergraph initialization + FM-style refinement.

Uses the same input CSV schemas as optimize_placement.py and placement_cost.py.
Latency mode is a PROXY until coefficients are fitted from worker timing data.
No third-party dependencies. The hypergraph initializer is a lightweight
co-access heuristic, NOT KaHyPar/multilevel hypergraph partitioning.
"""
import argparse
import csv
import hashlib
import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path


def rows(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        yield from csv.DictReader(f)


def load(args):
    meta = {}
    for r in rows(args.metadata):
        i = int(r['list_id'])
        if i in meta: raise ValueError('duplicate metadata ID')
        meta[i] = (int(r['list_size']), int(r['encoded_bytes']))
    n = len(meta)
    if set(meta) != set(range(n)) or any(a < 0 or b < 0 for a,b in meta.values()):
        raise ValueError('invalid metadata')
    owners = [-1] * n
    for r in rows(args.ownership):
        i, p = int(r['list_id']), int(r['owner'])
        if not 0 <= i < n or owners[i] != -1 or not 0 <= p < args.workers:
            raise ValueError('invalid ownership')
        if int(r['list_size']) != meta[i][0] or int(r['encoded_bytes']) != meta[i][1]:
            raise ValueError('ownership metadata mismatch')
        owners[i] = p
    if -1 in owners: raise ValueError('missing owner')
    traces, qids = [], set()
    for r in rows(args.traces):
        q = int(r['query_id'])
        ids = [int(v) for v in r['list_ids'].split(';') if v.strip()]
        if q in qids or len(ids) != len(set(ids)) or not ids or any(i < 0 or i >= n for i in ids):
            raise ValueError('invalid trace')
        if int(r['nprobe']) != len(ids): raise ValueError('trace nprobe mismatch')
        qids.add(q)
        traces.append(ids)
    if not traces: raise ValueError('empty traces')
    if args.manifest:
        manifest = json.loads(Path(args.manifest).read_text())
        if qids != set(map(int, manifest['query_splits']['profiling'])):
            raise ValueError('traces must match complete profiling split')
    return meta, owners, traces


class Model:
    def __init__(self, meta, owners, traces, args, baseline):
        self.meta, self.owners, self.traces, self.args = meta, owners[:], traces, args
        self.n, self.p, self.q = len(owners), args.workers, len(traces)
        self.sizes = [meta[i][0] for i in range(self.n)]
        self.bytes = [meta[i][1] for i in range(self.n)]
        self.incidence = [[] for _ in range(self.n)]
        for qi, ids in enumerate(traces):
            for lid in ids: self.incidence[lid].append(qi)
        self.storage = [0] * self.p
        self.loads = [[0] * self.p for _ in traces]
        self.counts = [[0] * self.p for _ in traces]
        for lid, owner in enumerate(owners): self.storage[owner] += self.bytes[lid]
        for qi, ids in enumerate(traces):
            for lid in ids:
                p = owners[lid]
                self.loads[qi][p] += self.sizes[lid]
                self.counts[qi][p] += 1
        self.capacity = (1 + args.tolerance) * sum(self.bytes) / self.p
        if max(self.storage) > self.capacity + 1e-5:
            raise ValueError('initial ownership exceeds storage limit')
        self.base_remote, self.base_critical = baseline
        self.den_remote = max(self.base_remote, 1)
        self.den_critical = max(self.base_critical, 1)
        self.total = sum(self.query_cost(q) for q in range(self.q))

    def query_cost(self, qi, loads=None, counts=None):
        loads = self.loads[qi] if loads is None else loads
        counts = self.counts[qi] if counts is None else counts
        remote = sum(v > 0 for v in counts[1:])
        if self.args.objective == 'vector':
            critical = max(loads)
        else:
            # This is a configurable proxy, NOT a calibrated CARC model.
            critical = max(self.args.fixed_ms * (counts[p] > 0) +
                           self.args.ms_per_vector * loads[p] +
                           self.args.ms_per_list * counts[p]
                           for p in range(self.p))
        return self.args.alpha * remote / self.den_remote + (1-self.args.alpha) * critical / self.den_critical

    def feasible(self, changes):
        delta = defaultdict(int)
        for lid, target in changes.items():
            if self.owners[lid] != target:
                delta[self.owners[lid]] -= self.bytes[lid]
                delta[target] += self.bytes[lid]
        return all(self.storage[p] + delta[p] <= self.capacity + 1e-5 and
                   self.storage[p] + delta[p] >= 0 for p in range(self.p))

    def change_delta(self, changes):
        affected = set()
        for lid in changes: affected.update(self.incidence[lid])
        diff = 0.0
        for qi in affected:
            loads = self.loads[qi].copy()
            counts = self.counts[qi].copy()
            for lid, target in changes.items():
                if qi not in self.incidence_lookup[lid]: continue
                old = self.owners[lid]
                if old == target: continue
                loads[old] -= self.sizes[lid]
                loads[target] += self.sizes[lid]
                counts[old] -= 1
                counts[target] += 1
            diff += self.query_cost(qi, loads, counts) - self.query_cost(qi)
        return diff, affected

    def apply(self, changes, delta, affected):
        for lid, target in changes.items():
            old = self.owners[lid]
            if old == target: continue
            self.storage[old] -= self.bytes[lid]
            self.storage[target] += self.bytes[lid]
            self.owners[lid] = target
        for qi in affected:
            loads = [0] * self.p
            counts = [0] * self.p
            for lid in self.traces[qi]:
                p = self.owners[lid]
                loads[p] += self.sizes[lid]
                counts[p] += 1
            self.loads[qi], self.counts[qi] = loads, counts
        self.total += delta

    def exact_score(self):
        return sum(self.query_cost(qi) for qi in range(self.q))


def raw_stats(meta, owners, traces, p):
    rem = crit = 0
    for ids in traces:
        load = [0] * p
        counts = [0] * p
        for lid in ids:
            w = owners[lid]
            load[w] += meta[lid][0]
            counts[w] += 1
        rem += sum(c > 0 for c in counts[1:])
        crit += max(load)
    return rem, crit


def hypergraph_seed(meta, owners, traces, args, rng):
    """Bounded hyperedge co-access heuristic, preserving storage capacity."""
    p = args.workers
    sizes = [meta[i][1] for i in range(len(owners))]
    capacity = (1 + args.tolerance) * sum(sizes) / p
    storage = [0] * p
    result = [-1] * len(owners)
    # Frequent lists first; each query is a hyperedge, not just pairwise edges.
    freq = Counter(lid for ids in traces for lid in ids)
    order = list(range(len(owners)))
    rng.shuffle(order)
    order.sort(key=lambda lid: (-freq[lid], -sizes[lid]))
    incident = [[] for _ in owners]
    for qi, ids in enumerate(traces):
        for lid in ids: incident[lid].append(qi)
    qworker = [Counter() for _ in traces]
    for lid in order:
        eligible = [w for w in range(p) if storage[w] + sizes[lid] <= capacity + 1e-5]
        if not eligible:
            # Seed heuristic may fail even if feasible assignment exists.
            raise ValueError('hypergraph seed could not satisfy storage capacity; try balanced initialization')
        # Co-location encourages hyperedge locality; occupancy penalty limits concentration.
        best = min(eligible, key=lambda w: (
            -sum(qworker[qi][w] for qi in incident[lid]) / max(1, len(incident[lid]))
            + args.seed_balance * (storage[w] + sizes[lid]) / max(capacity, 1),
            storage[w], w))
        result[lid] = best
        storage[best] += sizes[lid]
        for qi in incident[lid]: qworker[qi][best] += 1
    return result


def fm_refine(model, args, rng):
    """Bounded FM-style sequence: lock vertices, allow worsening, best-prefix rollback.

    Candidate gains are evaluated at the current state. The best feasible move
    is selected from a sampled pool each step, rather than a global gain heap.
    This is an FM-style approximation, not classical full FM.
    """
    model.incidence_lookup = [set(v) for v in model.incidence]
    active = [i for i in range(model.n) if model.incidence[i]]
    history = []
    for epoch in range(args.passes):
        rng.shuffle(active)
        locked = set()
        sequence = []
        initial_score = model.exact_score()
        best_score = initial_score
        best_prefix = 0
        for step in range(min(args.steps_per_pass, len(active))):
            pool = [lid for lid in active if lid not in locked]
            if not pool: break
            pool = rng.sample(pool, min(args.candidate_pool, len(pool)))
            chosen = None
            for lid in pool:
                src = model.owners[lid]
                for dest in range(model.p):
                    if dest == src: continue
                    changes = {lid: dest}
                    if not model.feasible(changes): continue
                    delta, affected = model.change_delta(changes)
                    if chosen is None or delta < chosen[0]:
                        chosen = (delta, lid, src, dest, affected)
            if chosen is None: break
            delta, lid, src, dest, affected = chosen
            model.apply({lid: dest}, delta, affected)
            locked.add(lid)
            sequence.append((lid, src, dest))
            current = model.exact_score()
            if current < best_score - args.min_gain:
                best_score, best_prefix = current, len(sequence)
        # Undo the suffix after the best feasible prefix (classic FM principle).
        for lid, src, dest in reversed(sequence[best_prefix:]):
            delta, affected = model.change_delta({lid: src})
            model.apply({lid: src}, delta, affected)
        actual = model.exact_score()
        history.append({'pass': epoch+1, 'proposed_moves': len(sequence),
                        'retained_moves': best_prefix, 'objective': actual})
        print(f'pass {epoch+1}: proposed={len(sequence)}, retained={best_prefix}, objective={actual:.8f}', flush=True)
        if best_prefix == 0: break
    return history


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('traces','metadata','ownership','output'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--manifest')
    p.add_argument('--report')
    p.add_argument('--workers', type=int, required=True)
    p.add_argument('--alpha', type=float, default=0.5)
    p.add_argument('--tolerance', type=float, default=0.05)
    p.add_argument('--initialization', choices=('balanced','hypergraph'), default='hypergraph')
    p.add_argument('--objective', choices=('vector','latency'), default='vector')
    p.add_argument('--fixed-ms', type=float, default=0.0)
    p.add_argument('--ms-per-vector', type=float, default=0.00001)
    p.add_argument('--ms-per-list', type=float, default=0.005)
    p.add_argument('--seed-balance', type=float, default=2.0)
    p.add_argument('--passes', type=int, default=3)
    p.add_argument('--steps-per-pass', type=int, default=100)
    p.add_argument('--candidate-pool', type=int, default=12)
    p.add_argument('--seed', type=int, default=451)
    p.add_argument('--min-gain', type=float, default=1e-10)
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args()
    if args.workers < 2 or not 0 <= args.alpha <= 1 or args.tolerance < 0 or args.passes < 1 or args.steps_per_pass < 1 or args.candidate_pool < 1:
        p.error('invalid configuration')
    if min(args.fixed_ms, args.ms_per_vector, args.ms_per_list, args.seed_balance) < 0:
        p.error('negative latency coefficient or seed-balance')
    out = Path(args.output)
    report = Path(args.report) if args.report else out.with_suffix('.json')
    if out.resolve() == report.resolve(): p.error('output and report paths must differ')
    if not args.overwrite and (out.exists() or report.exists()):
        p.error('output or report exists; choose a unique filename or --overwrite')
    start = time.perf_counter()
    meta, initial, traces = load(args)
    rng = random.Random(args.seed)
    base_remote, base_critical = raw_stats(meta, initial, traces, args.workers)
    if args.objective == 'latency':
        # The normalized critical denominator must use the SAME latency units.
        base_latency = 0.0
        for ids in traces:
            loads = [0]*args.workers; counts = [0]*args.workers
            for lid in ids:
                w = initial[lid]; loads[w] += meta[lid][0]; counts[w] += 1
            base_latency += max(args.fixed_ms*(counts[w]>0)+args.ms_per_vector*loads[w]+args.ms_per_list*counts[w] for w in range(args.workers))
        base_critical = base_latency
    seed = initial if args.initialization == 'balanced' else hypergraph_seed(meta, initial, traces, args, rng)
    model = Model(meta, seed, traces, args, (base_remote, base_critical))
    initial_score = model.exact_score()
    history = fm_refine(model, args, rng)
    final_score = model.exact_score()
    if final_score > initial_score + 1e-8:
        raise RuntimeError('refinement worsened objective')
    if max(model.storage) > model.capacity + 1e-5:
        raise RuntimeError('storage limit violated')
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['list_id','owner','list_size','encoded_bytes'])
        for lid, owner in enumerate(model.owners): writer.writerow([lid, owner, *meta[lid]])
    # Verify output by re-reading ownership, recomputing exact cost and storage.
    saved = [-1]*len(meta)
    for r in rows(out): saved[int(r['list_id'])] = int(r['owner'])
    if saved != model.owners: raise RuntimeError('saved ownership differs from in-memory placement')
    check = Model(meta, saved, traces, args, (base_remote, base_critical))
    if not math.isclose(check.exact_score(), final_score, rel_tol=1e-9, abs_tol=1e-9):
        raise RuntimeError('saved objective mismatch')
    final_remote, final_vectors = raw_stats(meta, saved, traces, args.workers)
    summary = {
        'method':'hypergraph-coaccess-seed + sampled-FM-style-refinement',
        'latency_model_calibrated': False,
        'workers':args.workers,'queries':len(traces),'lists':len(meta),
        'initialization':args.initialization,'objective':args.objective,
        'alpha':args.alpha,'tolerance':args.tolerance,'seed':args.seed,
        'coefficients_ms':{'fixed':args.fixed_ms,'per_vector':args.ms_per_vector,'per_list':args.ms_per_list},
        'baseline_remote_per_query':base_remote/len(traces),
        'final_remote_per_query':final_remote/len(traces),
        'final_critical_scanned_vectors_per_query':final_vectors/len(traces),
        'initial_normalized_objective':initial_score,
        'final_normalized_objective':final_score,
        'storage_imbalance':max(model.storage)/(sum(model.storage)/args.workers),
        'history':history,'optimization_seconds':time.perf_counter()-start,
        'input_sha256':{k:hashlib.sha256(Path(getattr(args,k)).read_bytes()).hexdigest() for k in ('traces','metadata','ownership')},
    }
    report.write_text(json.dumps(summary,indent=2)+'\n')
    print(f'PASS: objective {initial_score:.6f} -> {final_score:.6f}; critical vectors {final_vectors/len(traces):.1f}; remote {final_remote/len(traces):.3f}')
    print(f'Ownership: {out}\nReport: {report}')


if __name__ == '__main__':
    try: main()
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        raise SystemExit(f'ERROR: {exc}') from exc
