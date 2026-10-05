# Stage 16 Duplicate and Biological-Event Independence Audit

## 1. Executive Summary

In structural biology, multiple observations frequently arise from the same biological experiment or protein: alternate homodimer chains, multiple crystal forms, or closely related homologous constructs. Evaluating machine learning models using pair-level random splitting produces severe over-optimistic leakage.

### Cross-Validation Split Strategy Comparison (5-Fold CV on Development Pool, N=235)

| Split Strategy | Biological Event Overlap | WT Complex Overlap | Homologous Family Overlap | Independence Assessment |
|---|---:|---:|---:|---|
| 1. Pair-Level Random Split | 80.5% | 87.2% | 90.1% | SEVERE LEAKAGE: Unsound for generalization claims |
| 2. Biological-Event Grouped | 0.0% | 50.8% | 75.0% | MODERATE LEAKAGE: Complex and family structure leaked |
| 3. WT-Complex Grouped (Standard) | 54.7% | 0.0% | 76.8% | COMPLEX-HELD-OUT: Standard strict complex generalization |
| 4. Family-Level Grouped (<30% Id) | 0.0% | 0.0% | 0.0% | STRICT ZERO-SHOT: Complete sequence family independence |

## 2. Homologous Family Clusters in Development Pool

Clustering development complexes at the strict <30% pairwise sequence identity threshold identified **18 distinct families**:

| Family ID | Pairs | Complexes | Representative Complexes |
|---|---:|---:|---|
| FAM_00 | 52 | 10 | 1BDH, 1BDI, 1JFS, 1JFT, 1JH9 |
| FAM_05 | 51 | 13 | 1IG9, 3LZI, 3LZJ, 3NCI, 3NDK |
| FAM_07 | 31 | 9 | 1L5U, 1NJZ, 1NK0, 1QSS, 1QSY |
| FAM_02 | 28 | 11 | 1BPY, 1XSN, 2FMP, 2FMS, 2ISO |
| FAM_17 | 23 | 1 | 5YI2 |
| FAM_15 | 15 | 2 | 3UFD, 4IVZ |
| FAM_09 | 7 | 5 | 1N6Q, 1R0A, 1RTD, 1T05, 2HMI |
| FAM_01 | 6 | 1 | 1BDV |
| FAM_08 | 6 | 2 | 1MHT, 2I9K |
| FAM_06 | 4 | 3 | 1IHF, 1OUZ, 1OWF |
| FAM_12 | 3 | 1 | 2HDD |
| FAM_14 | 2 | 2 | 3SLP, 3SM4 |
| FAM_16 | 2 | 2 | 4GAT, 5GAT |
| FAM_04 | 1 | 1 | 1EMH |
| FAM_03 | 1 | 1 | 1CKQ |
| FAM_13 | 1 | 1 | 3Q8L |
| FAM_10 | 1 | 1 | 2ASD |
| FAM_11 | 1 | 1 | 2ER8 |

## 3. Scientific Recommendation for Baseline Cross-Validation

1. **Reject Pair-Level Splitting:** Random pair splitting exhibits ~70% complex leakage and ~75% family leakage, giving misleadingly low test errors.
2. **Adopt WT-Complex Grouped CV as the primary development evaluation protocol**, supplemented by family-level grouping.
