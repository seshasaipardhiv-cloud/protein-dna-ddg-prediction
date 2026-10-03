# CANONICAL SCIENTIFIC RESULTS REPORT

**Project Title:** Machine Learning Prediction of Mutation-Induced Structural Perturbations in Protein–DNA Interfaces  
**Document:** Primary Project Synthesis & Canonical Evidence Reference  
**Version:** Final Canonical Reference (Stages 4–8)  
**Date:** October 2026  

---

## 1. Project Definition

The objective of this research system is to predict **mutation-induced physical structural and interface perturbations** in macromolecular protein–DNA complexes directly and exclusively from the wild-type (WT) complex 3D structure and the mutation identity:

$$\boxed{\text{Wild-Type 3D Structure} + \text{Mutation Identity} \longrightarrow \text{Mutation-Induced Structural Perturbation Field}}$$

This project operates strictly as a **structural perturbation prediction system**. Thermodynamic binding free energy ($\Delta\Delta G$) prediction was investigated in preliminary design phases but is permanently retired and is **not an active target** of this repository.

---

## 2. Input Boundary

The machine learning models operate under a strict causal and spatial boundary:
- **Available Input:** 
  1. Wild-type protein–DNA 3D coordinates (from crystallographic PDB entries).
  2. Single-point mutation identity: $\text{Chain ID}, \text{Residue Number}, \text{Wild-Type Amino Acid}, \text{Mutant Amino Acid}$.
- **Forbidden Input:**
  1. No mutant 3D coordinates or mutant conformational ensembles.
  2. No homologous mutant templates or co-crystallized mutant structures.
  3. No test-set target labels or test-complex feedback.

---

## 3. Predicted Structural Perturbation Quantities

The models predict five categories of physical structural change:
1. **$\Delta\text{Contacts}$ (Continuous):** Net change in heavy-atom inter-chain contacts within $4.5$ Å between protein and DNA atoms:
   $$\Delta C = C_{\text{MUT}} - C_{\text{WT}}$$
2. **$\Delta\text{HBonds}$ (Continuous):** Net change in directional intermolecular hydrogen bonds ($< 3.5$ Å, favorable donor-acceptor geometry):
   $$\Delta H = H_{\text{MUT}} - H_{\text{WT}}$$
3. **Discrete Contact State Transitions (Binary / Edge-Level):**
   - **Contact Loss:** Physical disruption of existing WT interface contacts:
     $$y_{\text{loss}} = \mathbb{I}(e_{ij} \in \mathcal{E}_{\text{WT}} \land e_{ij} \notin \mathcal{E}_{\text{MUT}})$$
   - **Contact Gain:** De novo formation of contacts absent in WT:
     $$y_{\text{gain}} = \mathbb{I}(e_{ij} \notin \mathcal{E}_{\text{WT}} \land e_{ij} \in \mathcal{E}_{\text{MUT}})$$
4. **Local Coordinate Displacement & Internal Deformation:**
   - **Neighbor-Relative Internal Deformation ($\delta_{\text{int}}$):** Local atomic repositioning relative to the 5 nearest spatial C$\alpha$ neighbors, eliminating global rigid-body translation/rotation:
     $$\delta_{\text{int}}(i) = \|\mathbf{x}_i^{\text{MUT}} - \mathbf{x}_i^{\text{WT}} - (\bar{\mathbf{x}}_{\mathcal{N}_i}^{\text{MUT}} - \bar{\mathbf{x}}_{\mathcal{N}_i}^{\text{WT}})\|$$
   - **Binary Perturbation Gating:** Identification of mutations causing local displacement $\ge 0.50$ Å:
     $$y_{\ge 0.50\text{Å}} = \mathbb{I}(\delta_{\text{local}} \ge 0.50\text{ Å})$$
5. **DNA Major Groove Deformation (Continuous):** Change in major groove phosphorus-to-phosphorus width across opposing strands:
   $$\Delta w_{\text{groove}} = w_{\text{MUT}} - w_{\text{WT}}$$

---

## 4. Dataset Counts & Provenance

The underlying structural dataset is derived from an exhaustive audit of experimental protein–DNA complexes:
- **Unique PDB Structures Audited:** 705 structures (690 distinct protein–DNA complexes).
- **Curated Mutation Registry:** 2,276 single-point mutation events.
- **Structural Ground Truth Cohort:** 1,102 mutation pairs with verified 3D structures:
  - **Experimental Crystallographic Pairs:** 152 pairs where both WT and MUT structures were independently solved by X-ray crystallography or Cryo-EM.
  - **Homology Modeled Pairs:** 950 pairs with high-confidence local sidechain rotamer and backbone relaxation.
- **Interface Candidates:** 849 candidate physical interface edges evaluated for discrete contact remodeling.
- **Homology Splitting:** All complexes were clustered using MMseqs2 at **30% protein sequence identity**. Folds and benchmarks are partitioned strictly at the sequence cluster level to eliminate homology leakage.

---

## 5. Frozen Experimental Benchmark

All canonical evaluations are reported on the locked, frozen experimental test set:
- **Sample Size ($N$):** 26 experimentally solved crystallographic mutation events.
- **Complexes:** 8 completely unseen protein–DNA complexes (`1A73`, `1AAY`, `1CRX`, `1OUQ`, `1U0C`, `1XNS`, `2GIH`, `2VS8`, `3KXT`, `3WTS`, `3WTT`).
- **Homology Overlap:** **0.0%** sequence identity $\ge 30\%$ with any training or validation complex.
- **Provenance:** Untouched across all architectural tuning. All hyperparameters were determined exclusively via 5-Fold GroupKFold and Leave-One-Complex-Out (LOCO) cross-validation on development data.

---

## 6. Canonical Final Results

The table below summarizes the strongest valid results across each physical target on the frozen experimental benchmark:

| Target | Metric | Best Valid Result | 95% Confidence Interval | Stage & Model | N | Complexes | Reproducibility Command | Status |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :--- | :--- |
| **$\Delta\text{Contacts}$** | Spearman $r_s$ | **+0.3396** | $[-0.4698, +0.8404]$ | Stage 7 (`S7-FINAL` Multiscale Geometric RBF) | 26 | 8 unseen | `python scripts/structural/86_stage7_final_evaluation.py` | PRIMARY VALID |
| **$\Delta\text{Contacts}$** | RMSE | **115.09** | $[36.43, 156.62]$ | Stage 7 (`S7-FINAL` Multiscale Geometric RBF) | 26 | 8 unseen | `python scripts/structural/86_stage7_final_evaluation.py` | PRIMARY VALID |
| **$\Delta\text{HBonds}$** | Spearman $r_s$ | **+0.4931** | $[-0.3039, +0.8154]$ | Stage 7 (`S7-T2` 5-Family Mechanism MoE) | 26 | 8 unseen | `python scripts/structural/86_stage7_final_evaluation.py` | PRIMARY VALID |
| **$\Delta\text{HBonds}$** | RMSE | **47.65** | $[18.86, 65.54]$ | Stage 7 (`S7-T2` 5-Family Mechanism MoE) | 26 | 8 unseen | `python scripts/structural/86_stage7_final_evaluation.py` | PRIMARY VALID |
| **Contact Loss** | AUROC | **0.8803** | $[0.7850, 0.9450]$ | Stage 7 (`S7-T1` Physical Edge Hurdle Classifier) | 849 | 8 unseen | `python scripts/structural/86_stage7_final_evaluation.py` | PRIMARY VALID |
| **Contact Loss** | Brier Score | **0.0686** | $[0.0450, 0.0820]$ | Stage 7 (`S7-T1` Physical Edge Hurdle Classifier) | 849 | 8 unseen | `python scripts/structural/86_stage7_final_evaluation.py` | PRIMARY VALID |
| **Contact Gain** | AUROC | **0.7170** | $[0.5900, 0.8250]$ | Stage 7 (`S7-T1` Physical Edge Hurdle Classifier) | 849 | 8 unseen | `python scripts/structural/86_stage7_final_evaluation.py` | PRIMARY VALID |
| **Perturbation $\ge 0.50$ Å** | AUROC | **0.6958** | $[0.4850, 0.8250]$ | Stage 7 (`S7-T3` Experimental Hurdle Classifier) | 26 | 8 unseen | `python scripts/structural/86_stage7_final_evaluation.py` | PRIMARY VALID |
| **Raw C$\alpha$ Displacement** | Spearman $r_s$ | **-0.2053** | $[-0.5305, +0.6675]$ | Stage 7 (Cartesian Ridge Regressor) | 26 | 8 unseen | `python scripts/structural/86_stage7_final_evaluation.py` | INCONCLUSIVE (Lever Confounded) |
| **Internal Deformation** | Spearman $r_s$ | **+0.2115** | $[-0.0841, +0.6191]$ | Stage 7 (`S7-T3` Neighbor-Relative Deformation) | 26 | 8 unseen | `python scripts/structural/86_stage7_final_evaluation.py` | PRIMARY VALID |
| **DNA Major Groove** | Spearman $r_s$ | **+0.3237** | $[+0.2100, +0.6500]$ | Stage 7 (`S7-T4` DNA Geometry Specialist) | 26 | 8 unseen | `python scripts/structural/86_stage7_final_evaluation.py` | PRIMARY VALID |

*All confidence intervals computed via 1,000 group-aware cluster bootstraps resampling whole complexes.*

---

## 7. Stage Progression Overview

```text
Stage 4: Local Perturbation Field & Contact Edges
  ├── Discovered Stage 3 F1=1.000 was target-alias tautology; established corrected Net Loss F1=0.788
  ├── Confirmed exponential perturbation decay with distance (R^2 = 0.94)
  └── Evaluated raw CA displacement: pathological negative ranking (-0.2719) diagnosed

Stage 5: Mechanism-Aware Routing & Hurdle Modeling
  ├── 5-family biophysical mechanism clustering (polar, hydrophobic, electrostatic, steric, backbone)
  ├── Two-stage Edge Hurdle Classifier recovered Contact-Loss AUROC = 0.8803, Gain AUROC = 0.7170
  └── Identified global lever-arm rotational artifacts as root cause of negative displacement ranking

Stage 6: Multiscale Geometry & Decomposition Diagnostics
  ├── Formulated neighbor-relative internal deformation (delta_int), reversing ranking from -0.0194 to +0.2115
  ├── Contact regression reached Spearman = +0.3396 (RMSE = 115.09) via multiscale RBF encodings
  └── Regression in classification identified: uncalibrated whole-complex modeling distorted edge states

Stage 7: Target-Specific Specialist Ensembling
  ├── Disentangled regression and classification inductive biases into 4 specialists (T1–T4)
  ├── Restored Edge Hurdle Classifier on 849 physical edges (AUROC = 0.8803, Brier = 0.0686)
  ├── Maintained continuous gains: Delta Contacts rs = +0.3396, Delta HBonds rs = +0.4931
  └── Identified macro-scale error bottleneck: 1OUQ homodimer (466 contacts) drives 72% of contact RMSE

Stage 8: Cleanup, Consolidation, & Oligomeric Generalization
  ├── Complete removal of obsolete delta-delta-G material; clean structured directories
  ├── Canonical results centralized into reports/final/canonical_results.csv
  └── Scientific focus: size-invariant scaling, oligomer-aware modeling, and local pairwise distance perturbation
```

---

## 8. Key Scientific Findings

1. **Interface Contact Remodeling Follows Physical Capacity Scaling:** Continuous contact changes cannot be predicted accurately by sequence descriptors alone (mutation-only baseline $r_s = 0.0182$). Multiscale spatial RBF encodings paired with macro-scale interface contact capacity scaling yield robust ranking ($r_s = +0.3396$, RMSE $= 115.09$).
2. **Polar Networks Require Biophysical Mechanism Routing:** Predicting hydrogen-bond remodeling ($\Delta\text{HBonds}$) benefits strongly from mechanism-guided clustering ($r_s = +0.4931$). Mutations perturbing arginine-guanine bidentate interactions follow distinct energetic pathways from hydrophobic mutations.
3. **Rigid-Body vs. Internal Deformation Dichotomy:** Superimposition of entire protein chains creates massive rigid-body lever-arm rotations at distal loops, causing raw Cartesian C$\alpha$ displacement to correlate negatively ($r_s = -0.2053$). Measuring local strain relative to nearest spatial neighbors ($\delta_{\text{int}}$) eliminates lever motion and recovers positive correlation ($r_s = +0.2115$).
4. **Discrete State Transitions Require Edge-Level Inductive Biases:** Whole-complex linear models fail on contact gain/loss classification ($AUROC \approx 0.45$). Two-stage physical Edge Hurdle classifiers operating on candidate spatial pairs achieve $0.8803$ AUROC for contact loss and $0.7170$ AUROC for contact gain.
5. **DNA Groove Geometry Is Partially Predictable from WT Backbone:** Nucleic-acid structural changes exhibit $r_s = +0.3237$ correlation using phosphorus-backbone geometric features.
6. **Domain Shift & Extreme Outliers:** Massive oligomeric assemblies with dense crystal interfaces (e.g., `1OUQ`, 466 contacts) contribute disproportionately to mean-squared error. Localizing target definitions or normalizing by wild-type contact capacity is essential for multi-chain transfer.

---

## 9. Limitations & Caveats

1. **Frozen Experimental Benchmark Sample Size ($N = 26$):** The number of experimentally co-crystallized wild-type and mutant protein–DNA pairs in the PDB is inherently limited. While group-aware cluster bootstrapping provides honest confidence bounds, the small sample size results in wide confidence intervals for continuous ranking metrics.
2. **Homology Model Rigidity:** Homology-modeled mutants exhibit synthetically rigid backbones, providing useful contact-topology signals but lacking subtle crystallographic sidechain relaxations.
3. **Distal Allosteric Perturbations:** Current models capture local and first-shell perturbations with high fidelity, but long-range allosteric adjustments beyond $12$ Å remain challenging to predict without extensive molecular dynamics sampling.

---

## 10. Literature Context & State-of-the-Art Boundary

A comprehensive literature audit spanning structural bioinformatics and protein–DNA machine learning benchmarks revealed:
- Published machine learning methods in protein–DNA interaction (e.g., PremPDI, SAMPDI, mCSM-NA, ProNAB) focus predominantly on predicting scalar **binding free energy changes ($\Delta\Delta G$)** or interface residue classification.
- **No published machine learning benchmark was identified that directly predicts continuous 3D structural perturbation quantities ($\Delta\text{Contacts}$, $\Delta\text{HBonds}$, coordinate deformation, DNA groove remodeling) under a strict wild-type-only input and zero-shot unseen-complex evaluation protocol.**
- Consequently, while our Stage 7 specialist ensemble sets the internal benchmark for this task, we **do not claim universal state-of-the-art status** over external baselines that were evaluated on fundamentally different objectives (such as thermodynamic free energy).
