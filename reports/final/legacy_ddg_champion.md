# Permanent Preservation of Legacy ΔΔG Champion

## Executive Summary
This document permanently preserves and audits the single highest valid, reproducible historical $\Delta\Delta G$ result from the legacy thermodynamic modeling line of this repository prior to the structural perturbation pivot.

Following a thorough search of Git history, historical benchmark summaries, metric CSVs, and stage reports up through Stage 94:
- **Historical Stage:** **Stage 76**
- **Model Name:** `Stage 76 Counterfactual Mechanism Graph + Extreme-Tail Causal Transport + Meta-Uncertainty Calibration + Stage 75 Residual Boost`
- **Official Benchmark Evaluation:** **$N = 976$ mutations across 93 unseen complexes** ($\text{SST} = 1444.0118$)
- **Official Status:** **REMAINS CANONICAL CHAMPION** (subsequent extensive exploration through Stage 94 was formally rejected: `REJECT_STAGE94_STAGE76_REMAINS_CHAMPION`, confirming Stage 76 as the peak valid result).

---

## Canonical Historical Metrics

| Metric | Exact Historical Value | Standard Reporting |
| :--- | :---: | :---: |
| **Capital $R^2$** | `0.30009940509810684` | **0.3001** |
| **Sum of Squared Errors (SSE)** | `1010.6647178653536` | **1010.6647** |
| **Root Mean Squared Error (RMSE)** | `1.0176036207484735` kcal/mol | **1.0176** kcal/mol |
| **Mean Absolute Error (MAE)** | `0.705073453417125` kcal/mol | **0.7051** kcal/mol |
| **Pearson Correlation ($r$)** | `0.5499094960401334` | **0.5499** |
| **Evaluation Cohort Size ($N$)** | `976` | **976 mutations** |
| **Number of Unseen Complexes** | `93` | **93 complexes** |
| **Total Sum of Squares (SST)** | `1444.0118` | **1444.0118** |
| **Complex Record vs Stage 75** | `58 Wins / 35 Losses / 0 Ties` | Net **+23** wins ($p = 0.0110$) |

---

## Provenance and Git Lineage

- **Primary Git Commit:** `fe976b730a4510d4db86eac4f8be9ce532e73852` (*Add Stage 76 counterfactual mechanism graph*)
- **Secondary Commit:** `4b80ec6f4d77e210b7b88c5256437f7711ddf51a` (*protein-dna interactions stage 76*)
- **Audit Confirmation Commit:** `43c3e376358a7232344317b2ae81f0dce9723e6b` (*Stage 94 Report: REJECT_STAGE94_STAGE76_REMAINS_CHAMPION*)
- **Original Source Files (Archived in Git History):**
  - `results/stage76/STAGE76_RESULT.json` (SHA256: `f0ba0dfbc190c151cc911664f794b324b2541b67f74e0ee8b8bab1f418dd618c`)
  - `results/stage76/STAGE76_REPORT.md` (SHA256: `b687d94e7aa6b817541bfccd2b3788f9c7f18891d0fefed8a3115f69f109a5a1`)
  - `results/stage76/STAGE76_PREDICTIONS.csv` (SHA256: `c674ce1c84da8393c3843836606819ed893dd6959ebb1b426803bcba6c362b0e`)
  - `results/stage76/STAGE76_RESULT.txt` (SHA256: `b48b7989288a40d22f48d73ab8d91bb142af383d2c87c475d51a314ce2443ad8`)
- **Reproduction Command:** `python scripts/stage76/99_final_benchmark.py`

---

## Dataset Definition & Evaluation Protocol
The legacy benchmark comprised 976 single-point mutations across 93 non-homologous protein-DNA complexes assembled from curated thermodynamic databases (ProNiT, SAMPDI, ProNAB, dbPTM). The evaluation was strictly blind and complex-held-out. Models operated given wild-type structure coordinates and mutation identity, predicting scalar binding affinity changes ($\Delta\Delta G$ in kcal/mol).

---

## Critical Scientific Caveats & Incomparability Clause
1. **No Co-Crystal Mutant Coordinates:** The legacy 976/93 benchmark did not possess experimentally resolved mutant crystal structures; it evaluated energetic consequences using WT structural coordinates and sequence/homology features.
2. **Current Paradigm:** The ongoing structural perturbation program evaluates experimentally resolved WT$\rightarrow$MUT structural pairs (252 safe pairs, 100 with experimental $\Delta\Delta G$).
3. **Mandatory Reporting Directive:** The historical Stage 76 champion is preserved as an immutable baseline reference. Any comparison between the legacy 976-case benchmark and models trained on the paired structural dataset MUST be classified as:
   $$\textbf{NOT\_DIRECTLY\_COMPARABLE / HISTORICAL\_REFERENCE\_ONLY}$$
   under no circumstances should a claim of "outperforming the legacy champion" be asserted without identical benchmark, target, split, and sample composition.
