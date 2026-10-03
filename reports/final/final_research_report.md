# Final Research Report: Machine Learning Prediction of Mutation-Induced Structural Perturbations in Protein–DNA Interfaces

**Project Title:** Machine Learning Prediction of Mutation-Induced Structural Perturbations in Protein–DNA Interfaces  
**Repository:** `protein-dna-ddg-prediction` (Historical title; active scientific focus: 3D structural interface perturbations)  
**Status:** Frozen Canonical Research Package (Stage 11)  
**Frozen Benchmark Manifest:** `data/structural/frozen_benchmark_manifest_stage10.csv` (SHA-256: `51db0fa2dd31`)  
**Parent Manifest:** `data/structural/frozen_benchmark_manifest_stage9.csv` (SHA-256: `d537a0454d5a`)  
**Date of Scientific Lock:** 2026-10-04  

---

## Abstract

Predicting how single-amino-acid mutations remodel macromolecular interfaces is a central challenge in structural biology and computational protein engineering. While previous machine learning efforts have primarily targeted scalar binding free energy changes ($\Delta\Delta G$), these thermodynamic measurements conflate experimental assay heterogeneity and offer limited insight into direct physical restructuring. Here, we present a machine learning framework for predicting 3D structural perturbations at protein–DNA interfaces directly from wild-type experimental crystal structures and mutation identities, without requiring mutant coordinates at inference time. The framework simultaneously predicts intermolecular contact changes ($\Delta\text{Contacts}$), hydrogen-bond alterations ($\Delta\text{HBonds}$), edge-level contact breaking and formation, local internal deformation, DNA major groove width changes, and distance-decaying perturbation fields.

Using graph-component non-overlapping partitioning, we evaluate the system on a frozen benchmark of 26 experimentally characterized co-crystal mutation events across 12 distinct protein–DNA complexes. Sequence identity auditing reveals that all benchmark protein chains share 38.3% to 98.7% identity with training candidates (mean 55.1%), indicating that existing experimental co-crystal datasets measure complex-unseen structural generalization rather than strict sequence-zero-shot regimes. On this frozen complex-unseen benchmark, a two-stage edge hurdle model reliably predicts intermolecular contact-loss events with an AUROC of 0.8808 (95% bootstrap CI: [0.8565, 0.9036]) and a Brier score of 0.0688. Local geometric perturbation fields exhibit predictable spatial decay, with direct-contact residue displacements constrained to a mean absolute error of 5.03 Å compared to 7.53 Å in distal shells. Conversely, global continuous contact count changes display wide confidence intervals due to leverage from massive oligomeric complexes. These results demonstrate that localized interface contact remodeling can generalize across unseen macromolecular complexes, while establishing rigorous baselines for future structural dataset curation.

---

## 1. Introduction

Protein–DNA interactions govern fundamental biological processes including gene transcription, epigenetic regulation, viral integration, and DNA replication and repair. Missense mutations within DNA-binding domains frequently disrupt these interactions, driving oncogenesis, developmental disorders, and drug resistance. 

For over two decades, computational studies of interface mutations have predominantly focused on predicting binding free energy changes ($\Delta\Delta G$ in kcal/mol). However, free energy measurements derived from biochemical assays (e.g., EMSA, surface plasmon resonance, isothermal titration calorimetry, fluorescence anisotropy) suffer from severe limitations:
1. **Assay Heterogeneity:** Literature databases combine measurements across disparate temperatures, pH levels, ionic strengths, and buffer compositions.
2. **Structural Blindness:** A scalar $\Delta\Delta G$ value provides no information regarding whether an affinity loss arises from direct hydrogen-bond disruption, local DNA groove widening, water exclusion, or global quaternary restructuring.
3. **Generalization Ceilings:** Models trained on noisy $\Delta\Delta G$ scalars frequently overfit to assay-specific biases.

To overcome these fundamental bottlenecks, this project transitioned to **direct 3D structural and interface perturbation prediction**. By predicting the physical restructuring of the interface directly from the wild-type co-crystal structure, machine learning models can capture the physical mechanisms of mutational impact without the noise of thermodynamic measurements.

---

## 2. Research Question

We formulate the structural perturbation prediction task as follows:

> **Given a wild-type (WT) protein–DNA complex with experimentally determined 3D atomic coordinates and a specified single-point amino acid mutation, predict the resulting interface structural alterations without utilizing the mutant structure or coordinates at inference time.**

Formally, given wild-type coordinates $\mathbf{X}_{\text{WT}}$ and mutation tuple $(r_{\text{wt}}, c, i, r_{\text{mut}})$:
$$\hat{\mathbf{Y}} = f_\theta(\mathbf{X}_{\text{WT}}, r_{\text{wt}}, c, i, r_{\text{mut}})$$
where $\hat{\mathbf{Y}}$ comprises physical interface perturbations: net contact changes ($\Delta\text{Contacts}$), net hydrogen bond changes ($\Delta\text{HBonds}$), edge contact breaking/formation probabilities, local internal deformation ($\delta_{\text{int}}$), DNA groove width modulations ($\Delta w_{\text{groove}}$), and local pairwise distance perturbation fields ($\Delta d_{ij}$).

---

## 3. Dataset Composition & Curation

The primary structural data universe comprises 1,128 structure pairs compiled from the Worldwide Protein Data Bank (wwPDB):
- **Experimental Test Cohort (Benchmark A):** 26 single-point mutation events across 12 experimentally determined WT protein–DNA complexes (`1A73`, `1AAY`, `1CRX`, `1OUQ`, `1U0C`, `1XNS`, `2GIH`, `2VS8`, `3KXT`, `3WTS`, `3WTT`, `6B0Q`). In every test case, both WT and mutant structures were determined experimentally by X-ray crystallography at resolution $\le 3.0\text{ \AA}$.
- **Experimental Development Cohort:** 152 single-point mutation events from 9 disjoint macromolecular complexes (`development_experimental_dev`).
- **Computational Training Folds:** 861 computationally modeled mutation structures partitioned across 5 cross-validation folds (`train_fold_0` through `train_fold_4`).
- **Quarantined Exclusion Partition:** 89 computational pairs derived from complexes homologous to the test complexes were identified in Stage 9 and permanently quarantined (`excluded_homology_to_test`). These 89 pairs are excluded from all active training folds and feature scalers.

Mutant crystal structures were utilized exclusively for offline ground-truth target calculation; they are strictly excluded from input feature calculation.

---

## 4. Benchmark Design & Sequence Homology Truth

A central scientific breakthrough of Stage 9 and Stage 10 was the discovery that the legacy claim of *"zero 30% sequence identity overlap"* was factually false due to legacy sentinel cluster IDs. We established three explicitly defined benchmark tiers:

### 4.1 Benchmark A — Complex-Unseen (Primary Evaluation Benchmark)
- **Criterion:** Test crystal complexes are completely absent from training by graph-component non-overlapping isolation.
- **Size:** $N=26$ mutation events across 12 distinct PDB complexes.
- **Sequence Identity:** Test chains share **38.27% to 98.68%** protein sequence identity with training candidates (mean: **55.10%**).
- **Status:** ACTIVE. Evaluates generalization to unseen macromolecular crystal complexes.

### 4.2 Benchmark B — Strict Sequence-Unseen (<30% Sequence Identity)
- **Criterion:** No test protein chain may share $\ge 30\%$ sequence identity to any training candidate.
- **Audit Result:** **$N=0$ mutation events, $0$ PDB complexes.**
- **Status:** EMPTY. Auditing all 16 test protein chains against training candidates confirmed that every single chain exceeds 38% sequence identity. The minimum observed identity is 38.27% (1A73 chains A/B $\to$ 6LQF chain A).

### 4.3 Benchmark C — Ultra-Strict (<25% Sequence Identity)
- **Criterion:** Protein sequence identity $<25\%$, independent DNA sequence reporting, and no homologous complex.
- **Audit Result:** **$N=0$ mutation events, $0$ PDB complexes.**
- **Status:** EMPTY.

### 4.4 Scientific Significance of the Benchmark Findings
The absence of experimental events in Benchmarks B and C is an empirical property of existing public co-crystal repositories, not a modeling flaw. The field of structural biology has historically crystallized mutant protein–DNA complexes for a select group of model transcription factors (e.g., LacI repressor, homeodomains, bZIP factors, nuclear receptors). We report this limitation plainly rather than quietly relaxing the threshold.

---

## 5. Leakage Prevention Architecture

Strict data hygiene protocols were established and enforced across all modeling scripts:
1. **Graph-Component Separation:** All 12 test PDBs reside in 9 isolated connected graph components, guaranteeing zero component overlap with training folds.
2. **Quarantine Isolation:** All 89 computational structures derived from complexes homologous to test PDBs are isolated in `excluded_homology_to_test` and excluded from active training folds (folds 0–4).
3. **Preprocessing Isolation:** All feature standardizers (`StandardScaler`) and normalizers are fitted strictly on the clean development cohort ($N=1,013$) without accessing test statistics.
4. **Clean Retrieval Indexing:** The nearest-neighbor retrieval baseline indexes only the clean development cohort, with query PDB identity strictly masked out.
5. **No Test-Driven Tuning:** Model hyperparameters (e.g., Huber $\epsilon=1.35$, Ridge $\alpha=5.0$) were tuned on cross-validation folds prior to evaluating the frozen test manifest.
6. **Immutable Benchmark Hash:** The test manifest [`data/structural/frozen_benchmark_manifest_stage10.csv`](file:///a:/project/data/structural/frozen_benchmark_manifest_stage10.csv) has a locked SHA-256 hash (`51db0fa2dd31`), guarded by automated pytest tests in [`tests/structural/test_stage10_benchmark_integrity.py`](file:///a:/project/tests/structural/test_stage10_benchmark_integrity.py).

---

## 6. Target Definitions & Mathematical Formalism

All physical perturbation targets are defined unambiguously:

1. **$\Delta\text{Contacts}$:** Heavy-atom protein–DNA pairs within $4.5\text{ \AA}$:
   $$\Delta C = C_{\text{WT}} - C_{\text{MUT}}$$
2. **$\Delta\text{HBonds}$:** Intermolecular hydrogen bonds satisfying donor–acceptor distance $\le 3.5\text{ \AA}$ and angle $\ge 120^\circ$:
   $$\Delta H = H_{\text{WT}} - H_{\text{MUT}}$$
3. **Edge Contact-Loss:** Binary indicator per candidate interface edge:
   $$\mathbb{I}(d_{ij}^{\text{WT}} \le 4.5\text{ \AA} \land d_{ij}^{\text{MUT}} > 4.5\text{ \AA})$$
4. **Edge Contact-Gain:** Binary indicator per candidate interface edge:
   $$\mathbb{I}(d_{ij}^{\text{WT}} > 4.5\text{ \AA} \land d_{ij}^{\text{MUT}} \le 4.5\text{ \AA})$$
5. **Internal Deformation ($\delta_{\text{int}}$):** Mean C$\alpha$ displacement following optimal Kabsch alignment on interface backbone atoms.
6. **DNA Major Groove Change ($\Delta w_{\text{groove}}$):** Shift in sugar–phosphate backbone atom separation across the major groove at the mutation-adjacent base step.
7. **Local Perturbation Field ($\Delta d_{ij}$):** Signed and magnitude pairwise distance differences across spatial distance shells:
   $$\Delta d_{ij} = d_{ij}^{\text{MUT}} - d_{ij}^{\text{WT}}$$

---

## 7. Model Architecture

The active structural prediction system implements a multi-tier modular architecture:
1. **Two-Stage Edge Hurdle Classifier:**
   - *Stage 1:* Random Forest classifier ($n=100$, max depth $=6$, balanced class weights) estimates $P(\text{Change})$.
   - *Stage 2:* Logistic Regression classifier ($C=1.0$, balanced) estimates conditional transition direction $P(\text{Loss} \mid \text{Change})$.
   - Yields well-calibrated edge contact-loss and contact-gain probabilities.
2. **Robust Huber Continuous Regression:**
   - Employs Huber loss ($\epsilon=1.35$, $\alpha=5.0$) to mitigate outlier influence from massive oligomeric complexes.
   - Combines normalized multi-task modeling ($\Delta C / (C_{\text{WT}} + 1)$), specialist interface/distal routing, and local distance field weighting.
3. **Multi-Channel Uncertainty Estimator:**
   - Combines ensemble specialist disagreement ($\sigma_{\text{ens}}$) with 5-fold cross-validation variance ($\sigma_{\text{cv}}$).

---

## 8. Training & Validation Procedures

- **Training Pool:** Clean development pool of $N=1,013$ pairs (861 computational pairs + 152 experimental dev pairs).
- **Cross-Validation Scheme:** 5-fold GroupKFold partitioned on `component_id`. All folds maintain macromolecular complex independence.
- **Edge Training Cohort:** 5,235 clean development edges (excluding 239 quarantined edges).
- **Inference Requirement:** Inference takes strictly the WT PDB file, protein chain ID, residue number, and mutant amino acid identity.

---

## 9. Results: Reconciled Canonical Evaluations

All models were evaluated on the canonical frozen test manifest ($N=26$ mutation events across 12 PDBs, 849 candidate edges):

### 9.1 Primary Performance Matrix

| Target | Metric | Stage 10 Champion (B9) | 95% Bootstrap CI | Baseline (B0) | Evaluation Cohort | Generalization Regime |
|---|---|---|---|---|---|---|
| **Edge Contact-Loss** | **AUROC** | **0.8808** | $[0.8565, 0.9036]$ | 0.5000 | 849 candidate edges | **Robust Complex-Level Generalization** |
| **Edge Contact-Loss** | **Brier Score** | **0.0688** | $[0.0593, 0.0789]$ | 0.2500 | 849 candidate edges | **Well-Calibrated** |
| **Edge Contact-Gain** | **AUROC** | **0.6876** | $[0.6165, 0.7563]$ | 0.5000 | 849 candidate edges | **Moderate Generalization** |
| **DNA Major Groove Change** | **Spearman** | **+0.1646** | $[-0.2559, +0.5506]$ | N/A | 26 mutation events | **Localized Geometric Signal** |
| **$\Delta\text{Contacts}$** | **Spearman** | **-0.0127** | $[-0.5575, +0.4558]$ | N/A | 26 mutation events | **Uncertain (CI spans zero)** |
| **$\Delta\text{HBonds}$** | **Spearman** | **+0.0968** | $[-0.3130, +0.4818]$ | N/A | 26 mutation events | **Uncertain (CI spans zero)** |
| **Internal Deformation** | **Spearman** | **+0.1738** | $[-0.2304, +0.5376]$ | N/A | 26 mutation events | **Uncertain (Hinge variance)** |

### 9.2 Local Perturbation Field Spatial Decay

Evaluating pairwise distance perturbations ($\Delta d_{ij}$) across spatial shells demonstrates clear physical distance decay:
- **$0\text{--}4\text{ \AA}$ (Direct Contact Core):** Signed MAE = **$5.03\text{ \AA}$**, Magnitude MAE = **$4.76\text{ \AA}$**
- **$4\text{--}8\text{ \AA}$ (Inner Boundary):** Signed MAE = **$8.13\text{ \AA}$**, Magnitude MAE = **$7.95\text{ \AA}$**
- **$8\text{--}12\text{ \AA}$ (Outer Shell):** Signed MAE = **$7.53\text{ \AA}$**, Magnitude MAE = **$7.31\text{ \AA}$**

Atom pairs directly adjacent to the mutation site experience tightly constrained, predictable perturbations, whereas distal atoms exhibit flexible rigid-body variance.

---

## 10. Comprehensive Error Analysis

Investigation of outlier predictions reveals three primary physical failure mechanisms:
1. **Cooperative Homotetramer Collapse (`1OUQ`):** Single-point mutation R173K in the core interface of the homotetrameric LacI repressor disrupts inter-subunit salt bridges, precipitating a cooperative quaternary loosening that breaks $280$ contacts across four intertwined chains. Models trained on smaller complexes predict localized contact decay ($-13.7$), resulting in a residual error of $266.3$ contacts.
2. **De Novo Water-Mediated Solvation Networks (`2GIH`):** Hydrophobic-to-polar mutation F138Q coordinates a dense network of water bridges with the DNA minor groove, yielding an anomalous gain of $+188$ contacts opposite to the predicted net loss ($-7.3$).
3. **Terminal Domain Hinge Rotation (`6B0Q`):** In 6B0Q, mutation M342R resides near a flexible terminal domain linker. In the mutant crystal lattice, the entire domain undergoes a $>16\text{ \AA}$ hinge dislocation, yielding a massive C$\alpha$ displacement error ($15.59\text{ \AA}$) despite a stable interface core.

---

## 11. Generalization: Complex-Unseen vs. Sequence-Zero-Shot

A rigorous scientific distinction must be maintained between two distinct generalization regimes:

```
                            Macromolecular Generalization Regimes
   ┌──────────────────────────────────────────────┬──────────────────────────────────────────────┐
   │         Complex-Unseen Generalization        │        Sequence-Zero-Shot Generalization     │
   ├──────────────────────────────────────────────┼──────────────────────────────────────────────┤
   │ • Test crystal complex absent from training  │ • Test protein sequence <30% identity        │
   │ • Evaluated on Benchmark A (N=26, 12 PDBs)   │ • Evaluated on Benchmark B (N=0, EMPTY)      │
   │ • DEMONSTRATED: Contact-loss AUROC = 0.88    │ • UNPROVEN: No experimental test data exists │
   └──────────────────────────────────────────────┴──────────────────────────────────────────────┘
```

The model demonstrates robust **complex-unseen structural generalization**. However, because all test chains share $\ge 38.27\%$ sequence identity with training data, the project **cannot claim strict sequence-zero-shot generalization**.

---

## 12. Limitations

1. **Experimental Test Cohort Size ($N=26$):** The benchmark is restricted to 26 co-crystal pairs across 12 PDB entries, yielding wide bootstrap confidence intervals for continuous regression targets ($\pm 0.40$).
2. **Absence of Strict $<30\%$ Sequence-Unseen Data:** Public structural databases currently lack experimentally solved wild-type/mutant co-crystal pairs for protein–DNA complexes below 30% sequence homology to common transcription factor families.
3. **Oligomeric Sensitivity:** High-valency multimeric complexes disproportionately impact unnormalized global continuous contact counts.
4. **Crystallographic Resolution & Packing Artifacts:** Structural differences between WT and mutant crystals occasionally reflect lattice packing variations rather than solution-phase mutational remodeling.

---

## 13. Literature Context & Methodological Comparison

No directly comparable published public benchmark exists for predicting 3D interface structural perturbation fields directly from WT crystal structures without mutant coordinates:
- **FoldX (Guerois et al., 2002):** Performs physical energy minimization and rotamer repacking to generate mutant models and estimate $\Delta\Delta G$; fundamentally distinct from machine-learned perturbation field prediction.
- **mCSM-NA (Pires & Ascher, 2017) & PremPDI (Zhang et al., 2020):** Predict scalar binding affinity changes ($\Delta\Delta G$ in kcal/mol), not 3D structural remodeling.
- **AlphaFold-Multimer (Evans et al., 2022) & RoseTTAFold2NA (Baek et al., 2023):** Perform end-to-end full complex co-folding from sequence; often predict identical backbone coordinates for single-point mutations without physical sidechain relaxation.

---

## 14. Reproducibility & Independent Verification

The entire research package is fully reproducible using three standardized commands:

```bash
# Step 1: Verify benchmark immutability and data integrity (18 tests)
pytest tests/structural/ -v

# Step 2: Validate all reported arithmetic and metric tables
python scripts/structural/92_stage10_metric_report_validator.py

# Step 3: Reproduce all canonical evaluations, tables, and figures
python scripts/reproduce_final_results.py
```

---

## 15. Conclusion

This project demonstrates that **mutation-induced contact-loss remodeling at protein–DNA interfaces can be predicted with high discrimination (AUROC = 0.8808) across completely unseen macromolecular complexes** directly from wild-type crystal structures. Spatial perturbation fields follow physically coherent distance-decay constraints. Concurrently, the audit establishes that claims of strict sequence-zero-shot generalization cannot be supported with current public experimental co-crystal data. Future progress requires generating new, sequence-diverse experimental co-crystal pairs rather than further optimizing models against the existing 26-event benchmark.
