
#!/usr/bin/env python3
"""Fit and validate worker scan-time models from timing CSVs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def load(paths):
    records = []

    for path in paths:
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                vectors = int(row["scanned_vectors"])
                lists = int(row["selected_lists"])
                seconds = float(row["scan_seconds"])

                if vectors < 0 or lists < 0 or seconds < 0:
                    raise ValueError(f"Invalid timing record in {path}")

                if lists == 0:
                    continue

                records.append({
                    "query_id": int(row["query_id"]),
                    "rank": int(row["rank"]),
                    "vectors": vectors,
                    "lists": lists,
                    "time_ms": seconds * 1000,
                    "placement": row["placement"],
                })

    if not records:
        raise ValueError("No usable timing records")

    return records


def design(records, with_lists):
    vectors = np.array(
        [r["vectors"] for r in records], dtype=float
    )
    columns = [np.ones(len(records)), vectors]

    if with_lists:
        lists = np.array(
            [r["lists"] for r in records], dtype=float
        )
        columns.append(lists)

    return np.column_stack(columns)


def fit(records, with_lists):
    X = design(records, with_lists)
    y = np.array([r["time_ms"] for r in records])

    coefficients, *_ = np.linalg.lstsq(X, y, rcond=None)
    return coefficients


def evaluate(records, coefficients, with_lists):
    X = design(records, with_lists)
    y = np.array([r["time_ms"] for r in records])
    predictions = np.maximum(X @ coefficients, 0)

    mae = float(np.mean(np.abs(y - predictions)))
    rmse = float(np.sqrt(np.mean((y - predictions) ** 2)))

    denominator = np.sum((y - np.mean(y)) ** 2)
    r2 = (
        float(1 - np.sum((y - predictions) ** 2) / denominator)
        if denominator > 0 else None
    )

    return {
        "mae_ms": mae,
        "rmse_ms": rmse,
        "r2": r2,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", nargs="+", required=True)
    parser.add_argument("--validation", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    train = load(args.train)
    validation = load(args.validation)

    train_ids = {r["query_id"] for r in train}
    validation_ids = {r["query_id"] for r in validation}

    if train_ids & validation_ids:
        raise ValueError("Training and validation query IDs overlap")

    results = {}

    for name, with_lists in [
        ("vector_only", False),
        ("vector_and_lists", True),
    ]:
        coefficients = fit(train, with_lists)

        results[name] = {
            "coefficients": coefficients.tolist(),
            "train": evaluate(train, coefficients, with_lists),
            "validation": evaluate(
                validation, coefficients, with_lists
            ),
        }

        print(f"\n{name}")
        print("Coefficients:", coefficients)
        print("Validation:", results[name]["validation"])

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2) + "\n")

    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
