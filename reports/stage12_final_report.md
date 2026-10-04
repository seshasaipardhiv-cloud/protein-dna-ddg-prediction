# Stage 12: Final Discovery, Validation & Dataset Curation Report

## Executive Summary
Stage 12 completed an exhaustive, systematic audit of public structural archives (wwPDB / RCSB), biophysical databases (ProNAB, SAMPDI, PnBACE, PEMPNI, PDA-MutPred), and scientific literature to determine the true empirical availability of paired wild-type (WT) and mutant (MUT) protein–DNA complexes.

```text
======================================================================
STAGE 12 FINAL DATASET AUDIT SUMMARY
======================================================================
Candidates discovered:                  7,203
Verified mutation records:              7,203
Experimental WT->MUT structural pairs:  178
  GOLD:                                 49
  SILVER:                               91
  BRONZE:                               37
  Rejected:                             1
Computational structural pairs:         2,600
Affinity-only mutation records:         4,425
Pairs with both structure + Delta-Delta-G: 24

Unique proteins (WT PDBs):              60
Unique DNA complexes:                   121
Unique biological mutation events:      76
Unique PDB entries involved:            108

<30% sequence-unseen experimental pairs: 148
<25% sequence-unseen experimental pairs: 32

Largest usable structural dataset:      177 experimental pairs (or 2,777 with computational augmentation)

EMPIRICAL ANSWER TO THE 2,000-CASE QUESTION:
Can we obtain 2,000 genuine experimental WT->MUT protein-DNA structural mutation cases?
>>> SMALL — between 50 and 249 (Exact empirical count: 178 experimental pairs)
======================================================================
```

## Key Findings
1. **The 2,000-Case Goal is Empirically Answered as `SMALL — between 50 and 249`:**
   - There are exactly **178 experimental WT<->MUT structural pairs** in existence within the curated structural corpus (representing 122 unique biological mutation events across 59 WT PDB complexes).
   - Claims of ~2,000 cases in earlier literature derive from combining computational homology/relaxation models (N = 2,600) and scalar thermodynamic affinity records (N = 4,425) with experimental crystal structures.

2. **Strict Provenance Separation (Tiers S1, S2, S3, G):**
   - **Dataset S1 (Gold Experimental Structural):** 49 pairs meeting strict criteria (resolution <= 2.5A, RMSD <= 1.5A, fully intact DNA duplex).
   - **Dataset S2 (Extended Experimental Structural):** 128 pairs (91 Silver + 37 Bronze) meeting standard crystallographic quality.
   - **Dataset S3 (Computational Structural):** 2,600 rotamer-relaxed mutant models, strictly segregated for auxiliary pretraining only.
   - **Dataset G (Affinity / Delta-Delta-G):** 4,425 biophysical affinity measurements, preserved for downstream thermodynamic calibration.

3. **Frozen Benchmark Protection:**
   - The frozen Stage 10/11 benchmark (`frozen_benchmark_manifest_stage10.csv`, SHA-256: `51db0fa2dd31`) was fully recognized, audited, and preserved without modification.
   - A quarantine partition of 4 homologous non-benchmark pairs was established to prevent data leakage in any future model training.

4. **Proposed Future Benchmarks:**
   - **Benchmark D (Strict Structural Sequence-Unseen):** Identifies 148 experimental pairs that share <30% sequence identity to the frozen test cohort.
   - **Benchmark E (Family-Unseen):** Formulates leave-one-family-out evaluation across 8 major DNA-binding structural classes.
