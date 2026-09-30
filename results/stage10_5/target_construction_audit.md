# Benchmark Target Construction Forensics Report

## 1. Executive Summary
- **Benchmark Size**: 976 mutations across 93 distinct PDB complexes.
- **Target Column**: `normalized_ddg_median` / `ddg`.
- **Target Lineage**:
  `data/raw/pronab_derived_mmcsm_na_single_mutations_raw.csv` (ProNAB / mCSM-NA)  
  $\longrightarrow$ `data/processed/mutation_structure_mapping_v2.csv` (`DeltaDeltaG`)  
  $\longrightarrow$ `data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet` (`normalized_ddg_median`).
- **Is the benchmark target a multi-observation consensus target?**  
  **NO.** The benchmark target is an **exact 1-to-1 copy** of the single literature value compiled in ProNAB / mCSM-NA (`max_abs_diff = 0.000000`).  
  The column name `normalized_ddg_median` was assigned in Stage 2 to conform to the training set schema, but `observation_count = 0.0` and `normalized_ddg_std = 0.0` across all 976 rows.

## 2. Replicate Availability in Literature Databases
When cross-referenced against the master 4,425-observation database (`repeated_observation_dataset.parquet`):
- **521 / 976 (53.4%)** benchmark mutations have records in the repeated-observation database.
- **321 / 976 (32.9%)** have **$\ge 2$ independent measurements** across literature sources.
- **655 / 976 (67.1%)** have only a single observation or were unique to the mCSM-NA ProNAB set.

### Benchmark Replicate Count Breakdown:
| Independent Observations per Mutation | Mutation Count |
| :---: | :---: |
| 1 | 200 |
| 2 | 70 |
| 3 | 22 |
| 4 | 34 |
| 5 | 35 |
| 6 | 160 |

## 3. Methodological Implication for Stage 10.5
Because the benchmark labels are **single raw experimental measurements** rather than averaged consensus values, individual measurement noise $\epsilon_i$ directly corrupts the target:
$$y_{\text{obs}, i} = \mu_i + \epsilon_i$$
This validates the scientific necessity of evaluating both **single-observation noise ceilings** and **consensus noise ceilings**.
