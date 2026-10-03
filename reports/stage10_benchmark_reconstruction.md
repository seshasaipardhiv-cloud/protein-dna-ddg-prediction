# Stage 10 Benchmark Reconstruction

## Source of Truth

The canonical frozen benchmark for Stage 10 is built from:
1. `data/structural/structural_splits.parquet` — component-level splits
2. `data/structural/structural_ml_master.parquet` — full feature/target table
3. `reports/stage9_homology_audit.csv` — per-chain sequence identity
4. `data/structural/frozen_benchmark_manifest_stage9.csv` — Stage 9 locked manifest

## Reconstruction Steps

1. Loaded all Tier A (experimental) pairs with `split_partition == final_experimental_test`.
2. Computed max protein sequence identity per test PDB from Stage 9 homology audit.
3. Applied 30% identity threshold to define Benchmark B.
4. Computed SHA-256 hash of each manifest.

## Key Finding

**ALL 12 test PDBs exceed the 30% identity threshold** (range: 38.27%–98.68%).

| PDB | Max Identity | Benchmark A | Benchmark B |
|---|---|---|---|
| 1A73 | 38.3% | ✅ | ❌ |
| 2VS8 | 38.8% | ✅ | ❌ |
| 3WTT | 40.2% | ✅ | ❌ |
| 3WTS | 40.2% | ✅ | ❌ |
| 1AAY | 40.3% | ✅ | ❌ |
| 6B0Q | 42.5% | ✅ | ❌ |
| 2GIH | 43.6% | ✅ | ❌ |
| 1OUQ | 52.8% | ✅ | ❌ |
| 1CRX | 52.8% | ✅ | ❌ |
| 1XNS | 52.8% | ✅ | ❌ |
| 3KXT | 98.2% | ✅ | ❌ |
| 1U0C | 98.7% | ✅ | ❌ |

## Consequence

- **Benchmark A (N=26):** Valid for evaluating *complex-level generalization*
- **Benchmark B:** N=0 events — too small for reliable evaluation

The prior phrase **"zero 30% sequence identity overlap"** was factually incorrect and must not be carried forward.
The correct description is: **"complex-unseen benchmark with protein sequence identity range 38–99% to training."**
