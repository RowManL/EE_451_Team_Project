
#!/usr/bin/env python3
"""Evaluate critical-worker prediction on held-out timing data."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_records(paths):
    queries = defaultdict(dict)

    for path in paths:
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                key = (row["placement"], int(row["query_id"]))
                rank = int(row["rank"])

                if rank in queries[key]:
                    raise ValueError(f"Duplicate rank for {key}")

                queries[key][rank] = {
                    "vectors": int(row["scanned_vectors"]),
                    "lists": int(row["selected_lists"]),
                    "time_ms": float(row["scan_seconds"]) * 1000,
                }

    return queries


def predict(records, coefficients):
    a, b = coefficients[:2]
    c = coefficients[2] if len(coefficients) == 3 else 0.0

    return np.array([
        max(0.0, a + b * r["vectors"] + c * r["lists"])
        if r["lists"] > 0 else 0.0
        for r in records
    ])


def evaluate(queries, coefficients, model_name):
    actual_critical = []
    predicted_critical = []
    correct = 0
    total = 0

    for _, rank_records in queries.items():
        ranks = sorted(rank_records)
        records = [rank_records[r] for r in ranks]

        actual = np.array([r["time_ms"] for r in records])

        if model_name == "vector_count":
            predicted = np.array([r["vectors"] for r in records])
            # Vector counts do not predict milliseconds.
            # Use the fitted vector-only coefficients for time prediction.
            time_predictions = predict(records, coefficients)
        else:
            predicted = predict(records, coefficients)
            time_predictions = predicted

        actual_rank = int(np.argmax(actual))
        predicted_rank = int(np.argmax(predicted))

        correct += actual_rank == predicted_rank
        total += 1

        actual_critical.append(float(np.max(actual)))
        predicted_critical.append(float(np.max(time_predictions)))

    actual_critical = np.array(actual_critical)
    predicted_critical = np.array(predicted_critical)

    mae = float(np.mean(
        np.abs(actual_critical - predicted_critical)
    ))

    rmse = float(np.sqrt(np.mean(
        (actual_critical - predicted_critical) ** 2
    )))

    denominator = float(np.sum(
        (actual_critical - np.mean(actual_critical)) ** 2
    ))

    r2 = (
        1 - float(np.sum(
            (actual_critical - predicted_critical) ** 2
        )) / denominator
        if denominator > 0 else None
    )

    return {
        "queries": total,
        "bottleneck_accuracy": correct / total,
        "critical_mae_ms": mae,
        "critical_rmse_ms": rmse,
        "critical_r2": r2,
        "actual_p50_ms": float(np.percentile(actual_critical, 50)),
        "actual_p95_ms": float(np.percentile(actual_critical, 95)),
        "actual_p99_ms": float(np.percentile(actual_critical, 99)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--validation", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    model = json.loads(Path(args.model).read_text())
    queries = load_records(args.validation)

    results = {}

    for name, coefficients in [
        ("vector_count", model["vector_only"]["coefficients"]),
        ("vector_only", model["vector_only"]["coefficients"]),
        ("vector_and_lists", model["vector_and_lists"]["coefficients"]),
    ]:
        results[name] = evaluate(queries, coefficients, name)

        print(f"\n{name}")
        for key, value in results[name].items():
            print(f"  {key}: {value:.6f}" if isinstance(value, float)
                  else f"  {key}: {value}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2) + "\n")

    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
