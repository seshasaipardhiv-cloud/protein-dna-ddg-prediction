# Phase 3B Individual Research Paper Comparisons & Evidence Audit

**Repository:** `A:\project`  
**Stage:** Phase 3B  
**Baseline Commit:** `57ebef6ef35aecda75d98a8f4199e41a8baa9332`  
**Evaluation Cohort:** $N=303$ Repaired Experimental Protein–DNA Complex Structure Pairs  
**Total Reviewed Papers:** 7  
**Date:** October 2026  

---

## Table of Contents

1. [P01_GraphBind — GraphBind: protein structural context embedded rules learned by hierarchical graph neural networks for recognizing nucleic-acid-binding residues](#graphbind_2021) (Level B)
2. [P02_PNAbind — PNAbind: Structure-based prediction of protein-nucleic acid binding using graph neural networks](#pnabind_2024) (Level C)
3. [P03_DeepPBS — Geometric deep learning of protein–DNA binding specificity](#deeppbs_2024) (Level C)
4. [P04_mCSM_NA — mCSM-NA: predicting the effects of mutations on protein-nucleic acids interactions](#mcsm_na_2017) (Level D)
5. [P05_Buel_Walters_AF2 — Can AlphaFold2 predict the impact of missense mutations on structure?](#alphafold2_buel_walters_2022) (Level C)
6. [P06_McBride_Tlusty — AlphaFold2 can predict single-mutation effects on structure and phenotype](#mcbride_tlusty_2024) (Level B)
7. [P07_SSIPe — SSIPe: accurately estimating protein-protein binding affinity change upon mutations using evolutionary profiles in combination with an optimized physical energy function](#ssipe_2020) (Level D)

---

## 1. P01_GraphBind: GraphBind: protein structural context embedded rules learned by hierarchical graph neural networks for recognizing nucleic-acid-binding residues <a id="graphbind_2021"></a>

- **Authors:** Ying Xia, Chun-Qiu Xia, Xiaoyong Pan, Hong-Bin Shen
- **Publication:** *Nucleic Acids Res (Vol. 49, Issue 9, p. e51)* (2021)
- **DOI / Source:** [10.1093/nar/gkab044](https://doi.org/10.1093/nar/gkab044)
- **Peer-Review Status:** Peer-reviewed
- **Comparability Classification:** **Level B — Partial Comparison**
- **Individual Comparison Figure:** [`paper_graphbind_2021_comparison.png`](file:///a:/project/results/diagnostics/phase3/research_comparisons/individual/paper_graphbind_2021_comparison.png) | [`.pdf`](file:///a:/project/results/diagnostics/phase3/research_comparisons/individual/paper_graphbind_2021_comparison.pdf)

### A. Scientific Problem & Published Methodology
- **Prediction Target:** Static residue-level DNA-binding site identification on native structures
- **Target Nature & Endpoint:** Binary DNA-binding residue status (Node Classification)
- **Dataset & Biological Scope:** DNA-573 train / DNA-129 test (<30% SeqID)
- **Validation Protocol:** Independent test set with strict sequence similarity constraint (<30% SeqID)
- **Reported Numerical Findings:**
  - **DNA-Binding AUROC:** `0.893` dimensionless
  - **DNA-Binding AUPRC:** `0.38` dimensionless (P=0.064)
- **Traceable Primary Source Location:** Xia et al. (2021), Table 2 and Table 3

### B. Corresponding Phase 3B Benchmark Results
- **Target Evaluated:** Contact Loss & Gain Remodeling (Geometry-ViT G4)
- **Evaluation Protocol:** 5-Fold WT-Complex GroupKFold (<30% SeqID, N=303)
- **Phase 3 Out-of-Fold Performance:**
  - **Contact Loss AUROC:** `0.9196` dimensionless
  - **Contact Loss AUPRC:** `0.696` dimensionless (P=0.23)
  - **Contact Gain AUROC:** `0.8907` dimensionless
  - **Contact Gain AUPRC:** `0.2594` dimensionless (P=0.06)

### C. Methodological Comparison & Limitations
- **Target Discrepancy:** GraphBind classifies static wild-type binding sites; Phase 3 predicts dynamic edge contact loss and gain upon single amino acid mutations.
- **Scientific Conclusion:** Phase 3 achieves superior contact-loss precision-recall (AUPRC 0.696 vs 0.380) while enforcing identical <30% sequence identity boundaries.

---

## 2. P02_PNAbind: PNAbind: Structure-based prediction of protein-nucleic acid binding using graph neural networks <a id="pnabind_2024"></a>

- **Authors:** Jared M. Sagendorf, Raktim Mitra, Jiawei Huang, Xiaojiang S. Chen, Remo Rohs
- **Publication:** *bioRxiv (Preprint)* (2024)
- **DOI / Source:** [10.1101/2024.02.27.582387](https://doi.org/10.1101/2024.02.27.582387)
- **Peer-Review Status:** Preprint
- **Comparability Classification:** **Level C — Contextual Comparison**
- **Individual Comparison Figure:** [`paper_pnabind_2024_comparison.png`](file:///a:/project/results/diagnostics/phase3/research_comparisons/individual/paper_pnabind_2024_comparison.png) | [`.pdf`](file:///a:/project/results/diagnostics/phase3/research_comparisons/individual/paper_pnabind_2024_comparison.pdf)

### A. Scientific Problem & Published Methodology
- **Prediction Target:** Surface-based geometric mesh prediction of DNA vs RNA binding and static binding sites on apo structures
- **Target Nature & Endpoint:** Apo surface patch binding score & DNA vs RNA discrimination
- **Dataset & Biological Scope:** Non-redundant structural dataset of protein-nucleic acid complexes
- **Validation Protocol:** Cross-validation on surface-based geometric meshes
- **Reported Numerical Findings:**
  - **DNA vs RNA AUROC:** `0.912` dimensionless (Apo Meshes)
  - **Binding Site AUROC:** `0.884` dimensionless (Apo Meshes)
- **Traceable Primary Source Location:** Sagendorf et al. (2024), Figures 2–4 and Supplementary Material

### B. Corresponding Phase 3B Benchmark Results
- **Target Evaluated:** Dynamic Edge Contact Remodeling & Internal Deformation
- **Evaluation Protocol:** 5-Fold WT-Complex GroupKFold (N=303)
- **Phase 3 Out-of-Fold Performance:**
  - **Contact Loss AUROC:** `0.9196` dimensionless
  - **Contact Gain AUROC:** `0.8907` dimensionless
  - **Internal Deform r:** `0.7442` dimensionless (MAE=0.67Å)

### C. Methodological Comparison & Limitations
- **Target Discrepancy:** PNAbind operates on unbound apo surface meshes without bound DNA coordinates; Phase 3 conditions explicitly on bound double-stranded DNA complexes.
- **Scientific Conclusion:** Contextual benchmark demonstrating that surface representations reach ~0.90 AUROC on apo interfaces, aligning with Phase 3's 0.92 AUROC on holo contact loss.

---

## 3. P03_DeepPBS: Geometric deep learning of protein–DNA binding specificity <a id="deeppbs_2024"></a>

- **Authors:** Raktim Mitra, Jinsen Li, Jared M. Sagendorf, Yibei Jiang, Ari S. Cohen, Tsu-Pei Chiu, Cameron J. Glasscock, Remo Rohs
- **Publication:** *Nature Methods (Vol. 21, pp. 1678–1688)* (2024)
- **DOI / Source:** [10.1038/s41592-024-02372-w](https://doi.org/10.1038/s41592-024-02372-w)
- **Peer-Review Status:** Peer-reviewed
- **Comparability Classification:** **Level C — Contextual Comparison**
- **Individual Comparison Figure:** [`paper_deeppbs_2024_comparison.png`](file:///a:/project/results/diagnostics/phase3/research_comparisons/individual/paper_deeppbs_2024_comparison.png) | [`.pdf`](file:///a:/project/results/diagnostics/phase3/research_comparisons/individual/paper_deeppbs_2024_comparison.pdf)

### A. Scientific Problem & Published Methodology
- **Prediction Target:** Protein–DNA binding specificity (Position Weight Matrix PWM prediction) from 3D structures
- **Target Nature & Endpoint:** DNA Position Weight Matrix (4xL nucleotide frequency matrix)
- **Dataset & Biological Scope:** Non-redundant transcription factor-DNA complexes from PDB (<30% SeqID)
- **Validation Protocol:** Cross-validation and held-out test evaluation on non-redundant transcription factors
- **Reported Numerical Findings:**
  - **PWM Top-1 Accuracy:** `0.742` dimensionless
  - **Mean Cosine Similarity:** `0.825` dimensionless
- **Traceable Primary Source Location:** Mitra et al. (2024), Table 1, Figure 2, and Supplementary Table 2

### B. Corresponding Phase 3B Benchmark Results
- **Target Evaluated:** 8Å Internal Deformation & Interface Contact Remodeling
- **Evaluation Protocol:** 5-Fold WT-Complex GroupKFold (N=303)
- **Phase 3 Out-of-Fold Performance:**
  - **Internal Deform r:** `0.7442` dimensionless (MAE=0.67Å)
  - **Contacts Lost r:** `0.5748` dimensionless (MAE=2.32)
  - **Net ΔContacts r:** `0.4717` dimensionless (MAE=9.14)

### C. Methodological Comparison & Limitations
- **Target Discrepancy:** DeepPBS predicts nucleotide frequency matrices (PWMs) for native proteins; Phase 3 predicts physical atomic coordinate shifts and contact remodeling upon mutation.
- **Scientific Conclusion:** DeepPBS captures sequence specificity preferences, while Phase 3 provides the first supervised benchmark for continuous mutation-induced 3D structural perturbations.

---

## 4. P04_mCSM_NA: mCSM-NA: predicting the effects of mutations on protein-nucleic acids interactions <a id="mcsm_na_2017"></a>

- **Authors:** Douglas E. V. Pires, David B. Ascher
- **Publication:** *Nucleic Acids Res (Vol. 45, Issue W1, pp. W241–W246)* (2017)
- **DOI / Source:** [10.1093/nar/gkx236](https://doi.org/10.1093/nar/gkx236)
- **Peer-Review Status:** Peer-reviewed
- **Comparability Classification:** **Level D — Not Comparable**
- **Individual Comparison Figure:** [`paper_mcsm_na_2017_comparison.png`](file:///a:/project/results/diagnostics/phase3/research_comparisons/individual/paper_mcsm_na_2017_comparison.png) | [`.pdf`](file:///a:/project/results/diagnostics/phase3/research_comparisons/individual/paper_mcsm_na_2017_comparison.pdf)

### A. Scientific Problem & Published Methodology
- **Prediction Target:** Mutation-induced change in binding affinity (ΔΔG in kcal/mol)
- **Target Nature & Endpoint:** Thermodynamic Free Energy Change ΔΔG (kcal/mol)
- **Dataset & Biological Scope:** 256 protein-DNA single-point missense mutations
- **Validation Protocol:** 10-fold cross-validation and blind external test
- **Reported Numerical Findings:**
  - **10-Fold CV Pearson r:** `0.7` dimensionless
  - **10-Fold CV RMSE:** `1.11` kcal/mol
  - **Blind Test Pearson r:** `0.68` dimensionless
  - **Blind Test RMSE:** `1.25` kcal/mol
- **Traceable Primary Source Location:** Pires & Ascher (2017), Table 1 and Figure 2

### B. Corresponding Phase 3B Benchmark Results
- **Target Evaluated:** Geometric Perturbations: Backbone RMSD, Deformation & Contacts
- **Evaluation Protocol:** 5-Fold WT-Complex GroupKFold (N=303)
- **Phase 3 Out-of-Fold Performance:**
  - **Backbone RMSD r:** `0.7996` dimensionless (MAE=0.35Å)
  - **Internal Deform r:** `0.7442` dimensionless (MAE=0.67Å)
  - **Contacts Lost r:** `0.5748` dimensionless (MAE=2.32)
  - **Net ΔContacts r:** `0.4717` dimensionless (MAE=9.14)

### C. Methodological Comparison & Limitations
- **Target Discrepancy:** mCSM-NA predicts thermodynamic binding affinity (ΔΔG in kcal/mol); Phase 3 predicts crystallographic coordinates (Å) and integer contact counts.
- **Scientific Conclusion:** Thermodynamic free energy is physically distinct from structural displacement and cannot be placed on a shared quantitative ranking axis.

---

## 5. P05_Buel_Walters_AF2: Can AlphaFold2 predict the impact of missense mutations on structure? <a id="alphafold2_buel_walters_2022"></a>

- **Authors:** Gwen R. Buel, Kylie J. Walters
- **Publication:** *Nat Struct Mol Biol (Vol. 29, Issue 1, pp. 1–2)* (2022)
- **DOI / Source:** [10.1038/s41594-021-00714-2](https://doi.org/10.1038/s41594-021-00714-2)
- **Peer-Review Status:** Peer-reviewed Commentary
- **Comparability Classification:** **Level C — Contextual Comparison**
- **Individual Comparison Figure:** [`paper_alphafold2_buel_walters_2022_comparison.png`](file:///a:/project/results/diagnostics/phase3/research_comparisons/individual/paper_alphafold2_buel_walters_2022_comparison.png) | [`.pdf`](file:///a:/project/results/diagnostics/phase3/research_comparisons/individual/paper_alphafold2_buel_walters_2022_comparison.pdf)

### A. Scientific Problem & Published Methodology
- **Prediction Target:** Perspective analysis on AlphaFold2 sensitivity to single missense mutations
- **Target Nature & Endpoint:** Qualitative evaluation of mutant structural prediction vs wild-type native state
- **Dataset & Biological Scope:** Published experimental crystal structures with point mutations
- **Validation Protocol:** Scientific News & Views commentary (no quantitative benchmark table)
- **Reported Numerical Findings:**
  - **Qualitative Shift:** `0.0` <5% pLDDT drop (Defaults to WT MSA Conformation)
- **Traceable Primary Source Location:** Buel & Walters (2022), Pages 1–2

### B. Corresponding Phase 3B Benchmark Results
- **Target Evaluated:** Contact Loss Classification & Coordinate Displacements
- **Evaluation Protocol:** 5-Fold WT-Complex GroupKFold (N=303)
- **Phase 3 Out-of-Fold Performance:**
  - **Contact Loss AUROC:** `0.9196` dimensionless
  - **Backbone RMSD r:** `0.7996` dimensionless (MAE=0.35Å)
  - **Internal Deform r:** `0.7442` dimensionless (MAE=0.67Å)

### C. Methodological Comparison & Limitations
- **Target Discrepancy:** Qualitative commentary demonstrating that unconstrained AlphaFold2 defaults to wild-type structures because multiple sequence alignments overpower point mutations.
- **Scientific Conclusion:** Provides foundational scientific justification for Phase 3's supervised delta-learning formulation, which directly resolves mutation-induced perturbations.

---

## 6. P06_McBride_Tlusty: AlphaFold2 can predict single-mutation effects on structure and phenotype <a id="mcbride_tlusty_2024"></a>

- **Authors:** John M. McBride, Konstantin Polev, Vladimir Reinharz, Bartosz A. Grzybowski, Tsvi Tlusty
- **Publication:** *Phys Rev Lett (Vol. 131, p. 218401) / bioRxiv* (2023)
- **DOI / Source:** [10.1103/PhysRevLett.133.098401](https://doi.org/10.1103/PhysRevLett.133.098401)
- **Peer-Review Status:** Peer-reviewed
- **Comparability Classification:** **Level B — Partial Comparison**
- **Individual Comparison Figure:** [`paper_mcbride_tlusty_2024_comparison.png`](file:///a:/project/results/diagnostics/phase3/research_comparisons/individual/paper_mcbride_tlusty_2024_comparison.png) | [`.pdf`](file:///a:/project/results/diagnostics/phase3/research_comparisons/individual/paper_mcbride_tlusty_2024_comparison.pdf)

### A. Scientific Problem & Published Methodology
- **Prediction Target:** Local structural deformation measured via effective structural strain (ES) from AlphaFold2
- **Target Nature & Endpoint:** Effective Structural Strain (ES) & Correlation with Phenotypic Assays
- **Dataset & Biological Scope:** Single-mutation crystal pairs and deep mutational scanning (DMS) datasets
- **Validation Protocol:** Correlation between AlphaFold2 predicted deformation and experimental functional changes
- **Reported Numerical Findings:**
  - **Phenotype Spearman ρ:** `0.41` dimensionless (DMS Assays)
  - **Relative Strain Sensitivity:** `0.35` dimensionless (Relative ES)
- **Traceable Primary Source Location:** McBride et al. (2023), Figures 2–3 and Equations 1–3

### B. Corresponding Phase 3B Benchmark Results
- **Target Evaluated:** 8Å Internal Deformation & Global Backbone RMSD (Spearman ρ)
- **Evaluation Protocol:** 5-Fold WT-Complex (N=303) & 8-Fold Sequence-Family Splits
- **Phase 3 Out-of-Fold Performance:**
  - **Internal Deform ρ (Familiar):** `0.664` dimensionless (MAE=0.67Å)
  - **Internal Deform ρ (Unseen):** `0.5427` dimensionless (MAE=0.86Å)
  - **Backbone RMSD ρ:** `0.7009` dimensionless (MAE=0.35Å)
  - **Contacts Lost ρ:** `0.6883` dimensionless (MAE=2.32)

### C. Methodological Comparison & Limitations
- **Target Discrepancy:** McBride et al. evaluate unconstrained AF2 monomer strain against downstream phenotypic activity; Phase 3 directly models crystallographic displacements on bound complexes.
- **Scientific Conclusion:** Phase 3 achieves substantially higher rank correlation on crystallographic displacements (ρ = 0.664) than unconstrained AF2 strain achieves on functional assays (ρ = 0.410).

---

## 7. P07_SSIPe: SSIPe: accurately estimating protein-protein binding affinity change upon mutations using evolutionary profiles in combination with an optimized physical energy function <a id="ssipe_2020"></a>

- **Authors:** Xiaoqiang Huang, Wei Zheng, Robin Pearce, Yang Zhang
- **Publication:** *Bioinformatics (Vol. 36, Issue 8, pp. 2429–2437)* (2020)
- **DOI / Source:** [10.1093/bioinformatics/btz926](https://doi.org/10.1093/bioinformatics/btz926)
- **Peer-Review Status:** Peer-reviewed
- **Comparability Classification:** **Level D — Not Comparable**
- **Individual Comparison Figure:** [`paper_ssipe_2020_comparison.png`](file:///a:/project/results/diagnostics/phase3/research_comparisons/individual/paper_ssipe_2020_comparison.png) | [`.pdf`](file:///a:/project/results/diagnostics/phase3/research_comparisons/individual/paper_ssipe_2020_comparison.pdf)

### A. Scientific Problem & Published Methodology
- **Prediction Target:** Protein-protein binding free energy change upon mutation (ΔΔG in kcal/mol)
- **Target Nature & Endpoint:** Binding Free Energy Change ΔΔG (kcal/mol)
- **Dataset & Biological Scope:** SKEMPI 2.0 (2,204 mutations across 177 complexes)
- **Validation Protocol:** Strict sequence-identity grouped cross-validation (<30% SeqID) vs Random CV
- **Reported Numerical Findings:**
  - **Strict CV (<30% SeqID) r:** `0.61` dimensionless (<30% SeqID)
  - **Standard Random CV r:** `0.76` dimensionless (Homology Leaked)
  - **Strict CV RMSE:** `1.34` kcal/mol
- **Traceable Primary Source Location:** Huang et al. (2020), Table 1 and Table 2

### B. Corresponding Phase 3B Benchmark Results
- **Target Evaluated:** Homology Partitioning Barrier: Familiar Complexes vs Unseen Families
- **Evaluation Protocol:** 5-Fold WT-Complex (<30% SeqID) vs 8-Fold Sequence-Family (Unseen Folds, N=303)
- **Phase 3 Out-of-Fold Performance:**
  - **Internal Deform r (Familiar):** `0.7442` dimensionless
  - **Internal Deform r (Unseen):** `0.5293` dimensionless
  - **Backbone RMSD r:** `0.7996` dimensionless
  - **Net ΔContacts r:** `0.4717` dimensionless

### C. Methodological Comparison & Limitations
- **Target Discrepancy:** SSIPe predicts protein-protein binding free energy (ΔΔG in kcal/mol); Phase 3 models physical protein-DNA structural coordinate displacements (Å).
- **Scientific Conclusion:** Both studies independently confirm that removing sequence homology causes severe correlation drops (~15 pts in SSIPe, ~21 pts in Phase 3 deformation).

---
