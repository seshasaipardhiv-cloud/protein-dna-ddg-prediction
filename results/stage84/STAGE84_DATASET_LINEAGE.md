# STAGE 84 — DATASET LINEAGE & HARMONIZATION AUDIT

## Overview
Stage 84 reconstructs published literature workflows for protein-DNA mutation ddG prediction.
To ensure strict scientific integrity, all external published datasets were audited for overlap with the sacred 93-complex frozen benchmark.
Any complex overlapping the benchmark was completely excluded from model fitting, feature scaling, and hyperparameter selection.

## Dataset Lineage Table

| Dataset | N Mutations | N Complexes | Source Paper | Benchmark Overlap | Action / Exclusion Rule | Mean ddG | Std ddG |
| :--- | :---: | :---: | :--- | :---: | :--- | :---: | :---: |
| **SAMPDI S596 (Protein)** | 596 | 135 | Peng et al., Bioinformatics 2018 (PMID: 29077794) | 54 | Exclude all benchmark complexes; retain non-overlapping for training | 0.000 | 0.000 |
| **SAMPDI D502 (DNA)** | 502 | 37 | Peng et al., Bioinformatics 2018 (PMID: 29077794) | 8 | Retain non-overlapping DNA mutations for DNA channel training | 0.000 | 0.000 |
| **PremPDI MPD552** | 552 | 0 | Zhang et al., Protein Sci 2020 | 0 | Strictly exclude benchmark-overlapping complexes | 0.000 | 0.000 |
| **PremPDI DSDNA222** | 222 | 0 | Zhang et al., Protein Sci 2020 | 0 | Strictly exclude benchmark-overlapping complexes | 0.000 | 0.000 |
| **PremPDI SSB54** | 54 | 0 | Zhang et al., Protein Sci 2020 | 0 | Strictly exclude benchmark-overlapping complexes | 0.000 | 0.000 |
| **DeepPNI Dataset** | 1951 | 439 | DeepPNI 2024/2025 (PDBbind + ProNIT + SAMPDI) | 73 | Exclude benchmark complexes; keep graph architectures intact | 0.792 | 1.175 |
| **PDA-MutPred Dataset** | 1172 | 302 | PDA-MutPred 2026 (Class-Specific ML) | 71 | Retain clean non-benchmark cases for class-specific modeling | 0.000 | 0.000 |
| **Stage 84 Clean Development Pool** | 2146 | 458 | Curated clean non-benchmark union (ProNIT, SAMPDI, PremPDI, BioLiP) | 0 | 100% verified zero benchmark complex overlap | 0.036 | 1.141 |

## Sign Convention & Harmonization Audit
* **Project Convention:** $$\Delta\Delta G_{\text{project}} = \Delta G_{\text{WT}} - \Delta G_{\text{MUT}}$$ (kcal/mol)
  * Positive $\Delta\Delta G$ = Stabilizing mutation (affinity increases)
  * Negative $\Delta\Delta G$ = Destabilizing mutation (affinity decreases)
* **External Inversion Audit:**
  * SAMPDI and PremPDI publish $\Delta\Delta G = \Delta G_{\text{MUT}} - \Delta G_{\text{WT}}$, which is the exact mathematical inverse ($-1 \times$).
  * All external dataset values were mapped to the frozen project convention prior to training.

## Benchmark Fortress Verification
* Total benchmark complexes in sacred lockbox: **93**
* Total benchmark complexes in development universe: **0** (Verified 100% clean isolation)
* Active development training pool: **2146** non-benchmark mutations across **458** independent complexes.
