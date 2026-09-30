# PDA-MutPred Reproduction Plan & Experiment Reconstruction

## Overview
This document contains the experimental reconstruction, mutation direction verification, target results, and reproducibility analysis for:
**PDA-MutPred: Reliable prediction of binding affinity change upon mutation in protein-DNA complexes** (Harini et al., *Int. J. Biol. Macromol.* 2026).

---

## 1. Experiment Reconstruction Matrix

| Component | Exact paper specification | Exact repository implementation | Known/unknown | Action required |
|---|---|---|---|---|
| **1. Dataset name** | ProNAB Protein-DNA mutation affinity dataset | Sourced from ProNAB (http://web.iitm.ac.in/bioinfo2/pronab/) | Known | Download/curate ProNAB protein-DNA mutation subset |
| **2. Dataset source** | ProNAB database (Protein Bioinformatics Lab, IIT Madras) & PDB | Referenced via IIT Madras ProNAB web server | Known | Retrieve raw complex structures from RCSB PDB and experimental binding entries from ProNAB |
| **3. Dataset version** | ProNAB 2024/2026 curated benchmark | UNKNOWN (unversioned in repo) | Partially Known | Extract the 1,169 mutation records matching the publication |
| **4. Number of protein-DNA complexes** | 256 protein-DNA complexes | UNKNOWN in repo script (script processes individual PDB inputs dynamically) | Known | Ensure dataset contains exactly the 256 distinct PDB complexes |
| **5. Number of mutations** | 1,169 single point mutations | UNKNOWN in repo | Known | Match the 1,169 mutation entries with experimental ΔΔG values |
| **6. Mutation type** | Single amino acid substitutions | Wild-type to mutant single amino acid substitution (e.g. A:F51A) | Known | Filter for single missense mutations in protein chains |
| **7. Molecule mutated** | Protein amino acid residue | Protein chains (e.g., A:F51A or homomers A-B:H49D) | Known | Verify mutation is in protein sequence interacting with DNA |
| **8. Train/validation/test split** | 10-fold cross-validation on full benchmark + 100-mutation independent blind test set | UNKNOWN (split files absent from repo) | Partially Known | Use 10-fold cross-validation across the benchmark and isolate the 100-mutation blind test set |
| **9. Exact split methodology** | 10-fold CV stratified by DNA strand type (single vs double stranded) and protein functional class | UNKNOWN in repo | Partially Known | Implement stratified 10-fold CV splitting by DNA strand and functional class |
| **10. Input features** | Sequence properties, 3D structural metrics, contact potentials, unfolding energies, and network graph topology | a_20vdrch.csv, dna_4vdrch.csv, potential_res.csv, otabase.txt | Known | Construct exact feature extraction pipeline implementing these feature categories |
| **11. Structural features** | Solvent accessible surface area (SASA via NACCESS), secondary structure (DSSP/Stride), unfolding free energy ($\Delta\Delta G_{fold}$ via FoldX) | FoldX, NACCESS, DSSP, Stride invoked via CLI subprocesses | Known | Standardize tool invocations for SASA, secondary structure, and FoldX $\Delta\Delta G_{fold}$ |
| **12. Interface/contact features** | Atomic contact counts at interface (vWd radii cutoff), side-chain hydrogen bonds (HBPLUS), residue-base contact potentials | Matrix distance lookup using a_20vdrch.csv, dna_4vdrch.csv, and potential_res.csv | Known | Implement interface contact counter based on author distance matrices |
| **13. Network/graph features** | Protein residue contact network graph metrics: Closeness centrality, degree, betweenness centrality | Computed via 
etworkx and iographs | Known | Implement residue network graph generator using 
etworkx / iographs |
| **14. Model architecture** | Supervised regression tree ensemble / gradient boosting / multi-linear regression stratified by DNA strand and protein class | UNKNOWN in repo (training script missing) | Known from paper | Implement XGBoost / Random Forest / MLR regression architectures |
| **15. Machine-learning algorithm** | XGBoost Regressor, Random Forest Regressor, and Multiple Linear Regression (MLR) | sklearn / xgboost | Known | Set up standard Scikit-Learn / XGBoost regressor pipelines |
| **16. Hyperparameters** | Default / grid-searched estimators, max_depth, learning rate for XGBoost/Random Forest | UNKNOWN in repo | UNKNOWN | Perform systematic grid search cross-validation to match paper baselines |
| **17. Loss function** | Mean Squared Error (MSE) / Mean Absolute Error (MAE) | UNKNOWN in repo | Known | Use standard regression MSE / MAE loss |
| **18. Optimizer** | Tree gradient boosting / MSE minimization | UNKNOWN in repo | Known | Standard scikit-learn / XGBoost training algorithms |
| **19. Number of epochs/iterations** | Number of boosting rounds / n_estimators | UNKNOWN in repo | UNKNOWN | Evaluate standard range 
_estimators in [100, 200, 500] |
| **20. Random seed** | UNKNOWN in paper | UNKNOWN in repo | UNKNOWN | Test with fixed standard seeds (42, 123, 2026) and report variance |
| **21. Evaluation metrics** | Pearson correlation coefficient ($), Mean Absolute Error ($ in kcal/mol), Root Mean Square Error ($) | Pearson $ and MAE computed on test folds | Known | Implement exact metric formulas ($, $, $) |
| **22. Cross-validation methodology** | 10-fold cross-validation | 10-fold CV / jack-knife mentioned in README | Known | Implement 10-fold CV with fold-level metric averaging |
| **23. Blind-test methodology** | Independent evaluation on 100 blind test mutations | UNKNOWN in repo | Known | Evaluate trained models on the held-out 100-mutation blind dataset |
| **24. Reported numerical results** | 10-fold CV:  = 0.69$,  = 0.73$ kcal/mol; Blind Test:  = 0.65$,  = 0.60$ kcal/mol; Self-Consistency:  = 0.84$,  = 0.52$ kcal/mol | In README: Self-consistency  = 0.74, MAE = 0.68$; Jack-knife  = 0.64, MAE = 0.82$ | Known | Benchmark reproduced metrics directly against these target numbers |
| **25. Baselines** | SAMPDI-3Dv2, PremPDI, mCSM-NA, FoldX empirical force field | UNKNOWN in repo | Known | Document baseline performance comparisons from paper |
| **26. Ablation studies** | Feature importance ranking (interface atomic contacts, FoldX $\Delta\Delta G_{fold}$, network closeness, side-chain H-bonds) | UNKNOWN in repo | Known | Implement feature ablation runs across each feature group |

---

## 2. Mutation Direction Verification

### Specific Question Checklist
- **What molecule is mutated?**
  - The **PROTEIN** is mutated (specifically, single amino acid substitutions in the protein chains of protein-DNA complexes).
  - DNA nucleotides remain wild-type / unmutated in the primary benchmark.
- **What is the input?**
  - The 3D atomic coordinates of the wild-type protein-DNA complex (PDB structure).
  - The mutation specification in the format Chain:WildTypeResidue_Position_MutantResidue (e.g. A:F51A).
- **What is predicted?**
  - The change in binding free energy upon protein mutation: **$\Delta\Delta G$** (in $\text{kcal/mol}$).
- **What does $\Delta\Delta G$ represent?**
  - $\Delta\Delta G = \Delta G_{\text{mutant}} - \Delta G_{\text{wild-type}}$ (or standard thermodynamic binding free energy difference, where a positive value typically indicates decreased binding affinity / destabilization and a negative value indicates increased binding affinity / stabilization, or vice-versa as defined by the ProNAB convention).
- **What experimental measurements are used as ground truth?**
  - Experimentally measured binding affinities ($\Delta\Delta G_{\text{exp}}$ in $\text{kcal/mol}$) compiled in the **ProNAB** database derived from experimental assays such as Isothermal Titration Calorimetry (ITC), Surface Plasmon Resonance (SPR), fluorescence spectroscopy, and electrophoretic mobility shift assays (EMSA) via dissociation constants:
    \Delta G = R T \ln(K_d)
    \Delta\Delta G = \Delta G_{\text{mut}} - \Delta G_{\text{WT}} = R T \ln\left(\frac{K_{d,\text{mut}}}{K_{d,\text{WT}}}\right)

---

## 3. Reproduction Targets

| Experiment | Dataset | Metric | Published Result | Evaluation Protocol |
|---|---|---|---:|---|
| **10-Fold Cross-Validation** | ProNAB Protein-DNA (1,169 mutations, 256 complexes) | Pearson Correlation ($) | **0.69** | 10-fold cross-validation with feature extraction on each fold |
| **10-Fold Cross-Validation** | ProNAB Protein-DNA (1,169 mutations, 256 complexes) | Mean Absolute Error (MAE) | **0.73 kcal/mol** | 10-fold cross-validation |
| **Independent Blind Test** | Blind Test Set (100 mutations) | Pearson Correlation ($) | **0.65** | Evaluation on 100 held-out mutations unseen during training |
| **Independent Blind Test** | Blind Test Set (100 mutations) | Mean Absolute Error (MAE) | **0.60 kcal/mol** | Evaluation on 100 held-out mutations |
| **Self-Consistency Test** | Full Training Set | Pearson Correlation ($) | **0.84** (0.74 in README) | Model trained and evaluated on all training samples |
| **Self-Consistency Test** | Full Training Set | Mean Absolute Error (MAE) | **0.52 kcal/mol** (0.68 in README) | Model trained and evaluated on all training samples |

---

## 4. Data and Code Availability Audit

- **Is the exact dataset publicly downloadable?**
  - **PARTIAL / NOT DIRECTLY IN REPO:** The ProNAB database is publicly accessible online, but the specific curated list on the IIT Madras web server is behind a bot/captcha verification challenge. The raw complexes are freely available in the RCSB PDB.
- **Is the processed dataset available?**
  - **NOT AVAILABLE** in the official repository (no pre-extracted feature CSV or split files committed).
- **Is the source code available?**
  - **PARTIAL:** The repository contains inference helper tables (a_20vdrch.csv, dna_4vdrch.csv, potential_res.csv, otabase.txt, x3dna-dssr) and the top half of a CGI inference script pdpredict_new_github.py. The complete training pipeline and model training scripts are **NOT AVAILABLE** in the repo.
- **Is a trained checkpoint available?**
  - **NOT AVAILABLE** (no saved model weights or serialized objects in the repository).
- **Are all required features reproducible?**
  - **YES (via open bioinformatic tools):** The features rely on well-defined structural biology tools: FoldX ($\Delta\Delta G_{fold}$), NACCESS (SASA), DSSP (secondary structure), 3DNA/DSSR (DNA strand pairing), NetworkX/biographs (residue network closeness), and distance-matrix contact potentials.
- **Are any proprietary/unavailable components required?**
  - **FoldX** requires an academic license registration from CRG.
  - **NACCESS** requires an academic license.
  - DSSP, 3DNA, NetworkX, and Biopython are freely available open-source tools.

---

## 5. Reproducibility Classification

**Classification:** **B. REPRODUCTION POSSIBLE WITH MINOR MISSING INFORMATION** (moving to **C. PARTIAL REPRODUCTION ONLY** if external tool licenses like FoldX cannot be run locally).

### Explanation:
1. **Strengths for Reproduction:** The core reference matrices (a_20vdrch.csv, dna_4vdrch.csv, potential_res.csv, otabase.txt, and x3dna-dssr) are preserved in the official repository. The dataset size (1,169 mutations, 256 complexes), feature types (contacts, unfolding free energy, SASA, hydrogen bonds, network closeness), and machine learning regression formulations (XGBoost/RF/MLR) are clearly defined in the publication.
2. **Missing Information to Reconstruct:** 
   - The authors did not commit the end-to-end model training script or saved checkpoints.
   - Exact hyperparameter configurations and random seeds are not documented in the repository.
   - The exact 100-mutation blind test split IDs need to be reconstructed or extracted from ProNAB.
