# Ablation Results

Full System = CA placement + OMP threads + LPT scheduling, one MPI worker per compute node. Each other config removes one component. QPS is mean ±  std over repetitions; '% vs full' < 0 means removing that component cost throughput.

## BigANN-100M, 4 workers

### throughput (QPS) and change vs full

| config | nprobe 64 | nprobe 128 | nprobe 256 | nprobe 512 |
|---|---|---|---|---|
| full | 1259 ± 7 (+0.0%) | 878 ± 3 (+0.0%) | 555 ± 5 (+0.0%) | 329 ± 2 (+0.0%) |
| no_lpt | 1139 ± 37 (-9.6%) | 799 ± 10 (-8.9%) | 509 ± 3 (-8.2%) | 302 ± 2 (-8.4%) |
| no_openmp | 470 ± 5 (-62.7%) | 286 ± 1 (-67.5%) | 165 ± 0 (-70.3%) | 91 ± 1 (-72.4%) |
| no_ca | 1227 ± 3 (-2.6%) | 857 ± 7 (-2.3%) | 543 ± 3 (-2.1%) | 323 ± 2 (-1.9%) |
| random | 1227 ± 10 (-2.6%) | 855 ± 6 (-2.6%) | 542 ± 4 (-2.3%) | 323 ± 2 (-2.0%) |
| mpi_only | 454 ± 6 (-64.0%) | 276 ± 2 (-68.6%) | 160 ± 1 (-71.1%) | 90 ± 0 (-72.8%) |

### What each component contributes

| config | removes | QPS lost vs full (Range over nprobe) |
|---|---|---|
| no_lpt | LPT thread scheduling | 8.2% - 9.6% |
| no_openmp | OpenMP threads | 62.7% - 72.4% |
| no_ca | Communication-Aware placement | 1.9% - 2.6% |
| random | size-aware placement too | 2.0% - 2.6% |
| mpi_only | everything (only MPI is left) | 64.0% - 72.8% |

### Details Per Nprobe

| config | nprobe | speedup vs serial | Recall@100 | remote workers/query | time_waiting | worker scan imbalance |
|---|---|---|---|---|---|---|
| full | 64 | 5.98x | 0.5504 | 3.00 | 14.2% | 1.194 |
| no_lpt | 64 | 5.41x | 0.5504 | 3.00 | 17.1% | 1.223 |
| no_openmp | 64 | 2.23x | 0.5504 | 3.00 | 17.0% | 1.242 |
| no_ca | 64 | 5.83x | 0.5504 | 3.00 | 14.9% | 1.227 |
| random | 64 | 5.83x | 0.5504 | 3.00 | 17.3% | 1.236 |
| mpi_only | 64 | 2.16x | 0.5504 | 3.00 | 18.9% | 1.279 |
| full | 128 | 7.85x | 0.5549 | 3.00 | 11.0% | 1.145 |
| no_lpt | 128 | 7.15x | 0.5549 | 3.00 | 12.2% | 1.161 |
| no_openmp | 128 | 2.55x | 0.5549 | 3.00 | 12.6% | 1.169 |
| no_ca | 128 | 7.67x | 0.5549 | 3.00 | 13.4% | 1.178 |
| random | 128 | 7.64x | 0.5549 | 3.00 | 13.6% | 1.183 |
| mpi_only | 128 | 2.47x | 0.5549 | 3.00 | 14.4% | 1.204 |
| full | 256 | 10.13x | 0.5564 | 3.00 | 8.8% | 1.110 |
| no_lpt | 256 | 9.30x | 0.5564 | 3.00 | 11.1% | 1.122 |
| no_openmp | 256 | 3.01x | 0.5564 | 3.00 | 9.5% | 1.121 |
| no_ca | 256 | 9.92x | 0.5564 | 3.00 | 10.0% | 1.136 |
| random | 256 | 9.90x | 0.5564 | 3.00 | 12.4% | 1.140 |
| mpi_only | 256 | 2.93x | 0.5564 | 3.00 | 11.0% | 1.150 |
| full | 512 | 10.82x | 0.5567 | 3.00 | 7.1% | 1.079 |
| no_lpt | 512 | 9.91x | 0.5567 | 3.00 | 8.1% | 1.096 |
| no_openmp | 512 | 2.99x | 0.5567 | 3.00 | 8.1% | 1.093 |
| no_ca | 512 | 10.62x | 0.5567 | 3.00 | 8.2% | 1.101 |
| random | 512 | 10.60x | 0.5567 | 3.00 | 9.8% | 1.106 |
| mpi_only | 512 | 2.94x | 0.5567 | 3.00 | 8.6% | 1.113 |

Recall@100 is identical for every config at each nprobe: components change speed but not results
