# EE_451_Team_Project
This repository contain the codebase for the final project for the EE451 class for the term of Fall 2026.

## Dataset Preparation

The project uses **SIFT1M, BigANN-10M, and BigANN-100M** for evaluating distributed IVF-PQ search. Due to their size, datasets and generated indexes are not included in the Git repository. Each user must prepare the datasets locally using the provided scripts.

### 1. Environment Setup

On macOS, run the setup script from the project root:

```bash
bash scripts/setup.sh
```

This installs the required dependencies and creates a Python virtual environment (`.venv`).

### 2. Prepare SIFT1M

```bash
.venv/bin/python scripts/prepare_sift_data.py
```

This downloads and validates the SIFT1M dataset, including learning vectors, database vectors, queries, and ground truth.

The files are stored in `data/sift1m/`.

### 3. Prepare BigANN

The same preparation script supports both BigANN dataset sizes.

**BigANN-10M:**

```bash
.venv/bin/python scripts/prepare_bigANN_data.py \
  --millions 10 \
  --output-root data \
  --download-base
```

**BigANN-100M:**

```bash
.venv/bin/python scripts/prepare_bigANN_data.py \
  --millions 100 \
  --output-root data \
  --download-base
```

The scripts download and validate the database, query, and corresponding ground-truth files.

### 4. Generated Directory Structure

```text
data/
├── sift1m/
│   ├── sift_learn.fvecs
│   ├── sift_base.fvecs
│   ├── sift_query.fvecs
│   ├── sift_groundtruth.ivecs
│   └── preparation.json
├── bigann10m/
│   ├── base.10M.u8bin
│   ├── query.public.10K.u8bin
│   ├── groundtruth.public.10K.ibin
│   └── preparation.json
└── bigann100m/
    ├── base.100M.u8bin
    ├── query.public.10K.u8bin
    ├── groundtruth.public.10K.ibin
    └── preparation.json
```

Each `preparation.json` records dataset metadata and reproducible profiling, validation, and evaluation query splits using a fixed random seed.