#!/usr/bin/env python3
"""T12: Evaluate an IVF-PQ ownership map using recorded query-to-list traces.

Standard-library only. No index training, search, or shard modification.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


def rows(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise ValueError(f'{path}: missing CSV header')
        yield from reader


def integer(value, label):
    try:
        result = int(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f'{label}: invalid integer {value!r}') from exc
    return result


def load_metadata(path):
    sizes, byte_sizes = {}, {}
    for line, row in enumerate(rows(path), 2):
        idx = integer(row['list_id'], f'metadata line {line} list_id')
        if idx < 0 or idx in sizes:
            raise ValueError(f'metadata line {line}: duplicate/negative list ID {idx}')
        size = integer(row['list_size'], f'metadata line {line} list_size')
        nbytes = integer(row['encoded_bytes'], f'metadata line {line} encoded_bytes')
        if size < 0 or nbytes < 0:
            raise ValueError(f'metadata line {line}: negative size')
        sizes[idx], byte_sizes[idx] = size, nbytes
    if not sizes or set(sizes) != set(range(len(sizes))):
        raise ValueError('metadata list IDs must cover 0..nlist-1')
    return sizes, byte_sizes


def load_ownership(path, sizes, byte_sizes):
    owners = {}
    for line, row in enumerate(rows(path), 2):
        idx = integer(row['list_id'], f'ownership line {line} list_id')
        owner = integer(row['owner'], f'ownership line {line} owner')
        if idx in owners or idx not in sizes or owner < 0:
            raise ValueError(f'ownership line {line}: invalid/duplicate list or owner')
        if row.get('list_size') not in (None, '') and integer(row['list_size'], 'ownership list_size') != sizes[idx]:
            raise ValueError(f'ownership line {line}: list_size differs from metadata')
        if row.get('encoded_bytes') not in (None, '') and integer(row['encoded_bytes'], 'ownership encoded_bytes') != byte_sizes[idx]:
            raise ValueError(f'ownership line {line}: encoded_bytes differs from metadata')
        owners[idx] = owner
    if set(owners) != set(sizes):
        raise ValueError('ownership map must contain every list exactly once')
    return owners


def load_traces(path, nlist, split_ids=None, split="profiling"):
    traces, seen = [], set()
    nprobe = None
    for line, row in enumerate(rows(path), 2):
        qid = integer(row['query_id'], f'trace line {line} query_id')
        probe = integer(row['nprobe'], f'trace line {line} nprobe')
        selected = [integer(x, f'trace line {line} list ID') for x in row['list_ids'].split(';') if x.strip()]
        if qid < 0 or qid in seen:
            raise ValueError(f'trace line {line}: duplicate/negative query ID')
        if split_ids is not None and qid not in split_ids:
            raise ValueError(f'trace line {line}: query ID {qid} not in {split} split')
        if probe <= 0 or len(selected) != probe or len(set(selected)) != probe:
            raise ValueError(f'trace line {line}: invalid number of unique selected lists')
        if any(x < 0 or x >= nlist for x in selected):
            raise ValueError(f'trace line {line}: list ID outside 0..{nlist-1}')
        if nprobe is not None and probe != nprobe:
            raise ValueError('mixed nprobe values; use one trace file per configuration')
        nprobe = probe
        seen.add(qid)
        traces.append((qid, selected))
    if not traces:
        raise ValueError('empty profiling trace')
    return traces, nprobe


def manifest_split_ids(path, split):
    obj = json.loads(Path(path).read_text(encoding='utf-8'))
    splits = obj['query_splits']
    if split not in splits:
        raise ValueError(f'manifest missing {split!r} query split')
    selected = list(map(int, splits[split]))
    if len(selected) != len(set(selected)) or any(q < 0 for q in selected):
        raise ValueError(f'manifest {split} split has duplicate or negative query IDs')
    return set(selected)


def evaluate(traces, owners, sizes, byte_sizes, workers, coordinator):
    worker_bytes = [0] * workers
    worker_vectors = [0] * workers
    for idx, owner in owners.items():
        worker_bytes[owner] += byte_sizes[idx]
        worker_vectors[owner] += sizes[idx]
    if any(b == 0 for b in worker_bytes):
        raise ValueError('one or more workers own zero encoded bytes')
    remote_sum = fanout_sum = critical_sum = scanned_sum = 0
    max_work_sum = 0
    per_worker_scans = [0] * workers
    remote_hist, fanout_hist = defaultdict(int), defaultdict(int)
    for _, selected in traces:
        load = [0] * workers
        participants = set()
        for idx in selected:
            owner = owners[idx]
            participants.add(owner)
            load[owner] += sizes[idx]
        remote = len(participants - {coordinator})
        critical = max(load)
        remote_sum += remote
        fanout_sum += len(participants)
        critical_sum += critical
        scanned_sum += sum(load)
        max_work_sum += critical / (sum(load) / workers) if sum(load) else 0
        for w in range(workers):
            per_worker_scans[w] += load[w]
        remote_hist[remote] += 1
        fanout_hist[len(participants)] += 1
    count = len(traces)
    mean_bytes = sum(worker_bytes) / workers
    mean_scans = sum(per_worker_scans) / workers
    return {
        'queries': count,
        'workers': workers,
        'coordinator_rank': coordinator,
        'avg_remote_requests': remote_sum / count,
        'avg_fanout': fanout_sum / count,
        'avg_critical_scanned_vectors': critical_sum / count,
        'avg_total_scanned_vectors': scanned_sum / count,
        'avg_query_scan_imbalance': max_work_sum / count,
        'cumulative_scan_imbalance': max(per_worker_scans) / mean_scans if mean_scans else None,
        'storage_imbalance_ratio': max(worker_bytes) / mean_bytes,
        'storage_imbalance_fraction': max(worker_bytes) / mean_bytes - 1,
        'worker_encoded_bytes': worker_bytes,
        'worker_vector_counts': worker_vectors,
        'worker_cumulative_scanned_vectors': per_worker_scans,
        'remote_requests_histogram': dict(sorted(remote_hist.items())),
        'fanout_histogram': dict(sorted(fanout_hist.items())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--traces', required=True, type=Path)
    parser.add_argument('--metadata', required=True, type=Path)
    parser.add_argument('--ownership', required=True, type=Path)
    parser.add_argument('--workers', type=int, required=True)
    parser.add_argument('--coordinator', type=int, default=0)
    parser.add_argument('--manifest', type=Path, help='Optional manifest for query-split verification')
    parser.add_argument('--split', choices=('profiling', 'validation', 'evaluation'),
                        default='profiling', help='Trace query split (default: profiling)')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.workers <= 0 or not 0 <= args.coordinator < args.workers:
        parser.error('invalid worker count or coordinator rank')
    sizes, byte_sizes = load_metadata(args.metadata)
    owners = load_ownership(args.ownership, sizes, byte_sizes)
    if max(owners.values()) >= args.workers:
        raise ValueError('ownership contains a worker outside configured range')
    allowed = manifest_split_ids(args.manifest, args.split) if args.manifest else None
    traces, nprobe = load_traces(args.traces, len(sizes), allowed, args.split)
    result = evaluate(traces, owners, sizes, byte_sizes, args.workers, args.coordinator)
    result['nprobe'] = nprobe
    result['split'] = args.split
    result['trace_path'] = str(args.traces)
    result['ownership_path'] = str(args.ownership)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(f"PASS: {result['queries']} queries, nprobe={nprobe}, workers={args.workers}")
    for name in ('avg_remote_requests', 'avg_fanout', 'avg_critical_scanned_vectors',
                 'storage_imbalance_ratio', 'cumulative_scan_imbalance'):
        print(f'  {name}: {result[name]:.6f}')
    print(f'Saved: {args.output}')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, KeyError, TypeError) as exc:
        raise SystemExit(f'ERROR: {exc}') from exc
