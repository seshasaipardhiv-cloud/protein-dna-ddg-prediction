# MASTER STAGE HISTORY: PROTEIN–DNA STRUCTURAL PERTURBATION ENGINE
**Repository:** `protein-dna-ddg-prediction` at `A:\project`  
**Scope:** Stages 1 through 24 & Canonical Benchmark Reset  
**Primary Objective:** Direct 3D Structural Perturbation Modeling in Protein–DNA Interfaces  
**Decoupling Status:** Permanent Decoupling from $\Delta\Delta G$ Literature Targets  
**Authoritative Date:** October 2026  

---

## 1. Executive Overview & Historical Lineage

This document constitutes the **single comprehensive historical report** for all development stages of the protein–DNA mutation modeling repository at `A:\project`. It synthesizes the experimental methodologies, machine learning architectures, statistical benchmark results, bug discoveries, forensic corrections, and architectural transitions across more than 24 iterations.

### 1.1 The Fundamental Paradigm Shift: From $\Delta\Delta G$ to Direct 3D Structural Perturbation
The project originated as an effort to predict binding free energy changes ($\Delta\Delta G$, in kcal/mol) induced by single amino acid mutations in protein–DNA complexes. Across Stages 1 through 15, extensive modeling revealed that published $\Delta\Delta G$ datasets (e.g., ProNAB, dbPTM, literature compilations) suffer from profound assay heterogeneity:
- Unstandardized measurement techniques (SPR vs ITC vs EMSA vs fluorescence polarization vs filter binding).
- Drastically different buffer ionic strengths, pH conditions, and temperatures ($4^\circ\text{C}$ to $37^\circ\text{C}$).
- High cross-laboratory disagreement on identical mutations ($\sigma_{\text{exp}} > 1.2$ kcal/mol).

In Stages 23–24 and the subsequent Project Reset, forensic analysis definitively showed that while structural features provide ranking and correlation signal, no ML model can surpass $R^2 \ge 0.50$ on multi-source literature $\Delta\Delta G$ without oracle assay leakage. 

Consequently, the primary objective was permanently pivoted to:
$$\boxed{\text{Wild-Type 3D Structure} + \text{Mutation Identity} \longrightarrow \text{3D Structural Perturbation Field}}$$

All structural changes in hydrogen bonding ($\Delta\text{HBonds}$) represent physical donor-acceptor hydrogen-bond counts (distinguished from thermodynamic enthalpy $\Delta H$). The active research objective is strictly physical 3D perturbations: residue contact loss and gain, hydrogen bond changes, solvent-accessible and buried surface areas ($\Delta\text{SASA}$, $\Delta\text{BSA}$), Kabsch-aligned coordinate displacement, internal deformation ($\delta_{\text{int}}$), interface RMSD, pairwise distance shifts, and DNA groove geometry.

---

## 2. Chronological Stage-by-Stage History

### Stage 1–3: Initial Framework & Target Formulation
- **Purpose:** Establish baseline graph neural network (GNN) and feature extraction pipelines for protein–DNA co-crystals.
- **Implementation:** Built PDB parsing with BioPython, constructed residue-level spatial graphs ($d_{\text{heavy}} \le 10$ Å), and extracted physics-based and evolutionary features (PSSM, ESM embeddings).
- **Datasets:** Initial ProNAB and mmCSM-DNA collections ($N \approx 1,500$ mutations).
- **Findings:** Global sequence-only models failed to generalize across protein families. Initial contact counts suffered from boundary sensitivity depending on cutoff radius.

### Stage 4: Multiscale Interface Representation & Contact Decay
- **Purpose:** Investigate spatial decay of perturbation effects around the mutation site.
- **Implementation:** Introduced multiscale distance shells (0–4 Å, 4–8 Å, 8–12 Å, 12–16 Å). Extracted node perturbation metrics, polar contact pairs, and counterfactual mutation tests.
- **Results:** Contact changes were heavily concentrated within 8 Å of the mutated residue; distant fluctuations reflected crystallographic thermal noise rather than mutation-directed signal.

### Stage 5: Hurdle Models & Mechanism Clustering
- **Purpose:** Decouple zero-inflation in contact changes from continuous magnitude prediction.
- **Implementation:** Two-stage Hurdle classifier/regressor for contacts and displacements. Implemented structural retrieval algorithms to query homologous wild-type interface geometry. Formulated neighbor-relative internal deformation ($\delta_{\text{int}}$).
- **Findings:** Point mutations in rigid interfaces often produce zero net contact change; continuous regression alone led to regression-to-the-mean artifacts.

### Stage 6: Rigid-Body vs Internal Deformation Decomposition
- **Purpose:** Diagnose large apparent coordinate displacements observed at distances $> 16$ Å from the mutation.
- **Implementation:** Developed rigid-body decomposition separating global whole-complex rotation from local internal deformation ($\delta_{\text{int}}$). Tested non-neural baselines (Ridge, Kernel Ridge, Random Forest).
- **Key Breakthrough:** Proved that apparent long-range Cα displacements were mathematical artifacts of whole-complex lever-arm rotation during global superimposition. True internal deformation decays to baseline within 8 Å.

### Stage 7–8: Specialist Architecture & Regime Clustering
- **Purpose:** Train task-specialized models for individual physical properties (contacts, H-bonds, SASA, RMSD).
- **Implementation:** Evaluated complex-level grouped cross-validation. Analyzed residual error distributions and local perturbation shells.
- **Results:** Geometry specialists outperformed all-in-one architectures on interface RMSD and local deformation.

### Stage 9–10: Strict Zero-Leakage Benchmark Reconstruction
- **Purpose:** Establish a frozen, leakage-free evaluation benchmark.
- **Implementation:** Created the 303-pair frozen benchmark (`frozen_benchmark_manifest_stage10.csv`) with strict complex-held-out grouped cross-validation. Audited sequence identity across folds using MMseqs2. Implemented bootstrap confidence intervals ($B = 1,000$).
- **Key Finding:** Sequence identity between train and test must be strictly constrained ($< 30\%$) to evaluate true generalization to novel protein families.

### Stage 11–13: PDB Universe Discovery & Structural Quality Tiers
- **Purpose:** Expand the structural cohort beyond mmCSM-DNA by scanning the entire Protein Data Bank for wild-type/mutant co-crystal pairs.
- **Implementation:** Automated PDB query engine identified $1,128$ candidate structure pairs. Established a rigorous 3-tier quality schema:
  - **Tier A (GOLD):** High-resolution ($\le 2.5$ Å) experimental wild-type and mutant co-crystals ($N = 132$).
  - **Tier B (SILVER):** Intermediate resolution ($2.5 - 3.5$ Å) experimental co-crystals ($N = 129$).
  - **Tier C (BRONZE):** High-quality experimental pairs with minor crystal packing variations ($N = 42$).
  - **Tier D (Quarantined):** Computational relaxations or structures with chain breaks / severe coordinate clash.

### Stage 14: Forensic Diagnosis of the Alignment Anomaly
- **Purpose:** Resolve catastrophic displacement prediction errors observed on Benchmark D.
- **Forensic Discovery 1 (Kabsch Superimposer Bug):** In earlier scripts, `Bio.PDB.Superimposer.set_atoms()` computed RMSD, but `.apply()` was never invoked to transform moving mutant coordinates. Consequently, coordinates were evaluated in raw crystallographic space. For pairs crystallized in different unit cell conventions (e.g. `5VMW` vs `5VMZ`), artificial displacements reached **426.34 Å**, inflating reported displacement MAE to 68.46 Å.
- **Correction:** Implemented rigorous Kabsch transformation $r' = R_{\text{Kabsch}} \cdot r + t$. True experimental Cα displacement was revealed to be **$0.57 \pm 0.49$ Å** (median 0.41 Å).

### Stage 15: Asymmetric Unit Stoichiometry & Tier C Artifacts
- **Purpose:** Investigate massive contact delta errors (MAE $> 300$ contacts) in development benchmarks.
- **Forensic Discovery 2 (Stoichiometry Conflation):** Interface contacts were previously summed indiscriminately across all chains in the crystallographic asymmetric unit. In 13.4% of experimental pairs (e.g. tetramer vs octamer in `1BP7`/`1T9I`), the WT and mutant were solved with different oligomeric states, introducing spurious deltas of $-1,096$ to $+4,860$ contacts.
- **Forensic Discovery 3 (Tier C Backbone Fixation):** Audited 950 computational relaxation structures and found their backbones were held rigidly fixed (Cα displacement $= 0.000$ Å, RMSD $= 0.000$ Å). Models co-trained on Tier C learned artificial zero-deformation priors that severely harmed experimental generalization.
- **Correction:** Enforced biological interface chain mapping and isolated pure experimental pairs ($N = 303$), reducing $\Delta\text{Contacts}$ MAE to **9.14 contacts**.

### Stage 16–17: Interface Edge Remodeling & Benchmark D3
- **Purpose:** Move from whole-complex aggregate counts to atomistic, residue-pair interface edge remodeling ($N = 35,561$ interface candidate edges, $d \le 12$ Å).
- **Implementation:** Formulated binary contact loss ($y_{\text{loss}}$) and contact gain ($y_{\text{gain}}$) for each candidate interface pair. Extracted radial basis function (RBF) distances, interface polarity, and electrostatic interactions.
- **Results:** Contact loss edge classification achieved **AUROC $> 0.91$**, replacing uninformative whole-complex binary flags.

### Stage 18: Spatial Decay & Calibrated Uncertainty
- **Purpose:** Build unified probabilistic predictors with well-calibrated confidence intervals.
- **Implementation:** Fitted local field models with exponential distance decay. Calibrated uncertainty ($\sigma$) using negative log-likelihood on held-out folds. Tested selective prediction across coverage levels (100%, 80%, 50%).
- **Results:** Predictive uncertainty correlated strongly with observed error ($\rho(\sigma, |\text{error}|) > +0.75$), enabling reliable risk-controlled selective prediction.

### Stage 19: Expanded Safe Pairs & Native H5 GBDT Retraining
- **Purpose:** Retrain gradient-boosted decision tree specialists on the curated 303 experimental safe pairs.
- **Implementation:** Trained Model H5 (HistGradientBoosting) with 76 multiscale features and serialized natively to `stage19_trained_h5_models.pkl`. Evaluated Benchmark D4 with frozen evaluation manifests.

### Stage 20: Structure-ViT (Model V0)
- **Purpose:** Develop attention-based vision transformer architectures capable of generalizing to unseen sequence families.
- **Implementation:** Model V0 implemented radial positional hierarchy (P2 encoding) over concentric shells. 
- **Results on Unseen Families:** Achieved $R^2 = \mathbf{+0.2409}$, $\text{MAE} = \mathbf{0.8561}$ Å, and Spearman $\rho = \mathbf{+0.5427}$ on internal deformation (34.3% error reduction over Zero-Change baseline). Under selective prediction at 50% coverage, MAE dropped to **0.5547 Å**.

### Stage 21: Geometry-Aware ViT (Model G4)
- **Purpose:** Integrate pairwise relative Euclidean distance self-attention for residue-pair edge remodeling.
- **Implementation:** 5 distance bins, structural role encodings, and relative distance bias in self-attention layers.
- **Results:** State-of-the-art residue-pair contact remodeling:
  - **Contact Loss:** $\text{AUROC} = \mathbf{0.9196}$, $\text{AUPRC} = \mathbf{0.6960}$, $\text{Brier} = \mathbf{0.0992}$, $F1 = \mathbf{0.6873}$.
  - **Contact Gain:** $\text{AUROC} = \mathbf{0.8907}$, $\text{AUPRC} = \mathbf{0.2594}$, $\text{Brier} = \mathbf{0.0950}$.

### Stage 22: Regime-Aware Router Ensemble (Model R3)
- **Purpose:** Construct an intelligent router that switches between specialist architectures based on wild-type interface geometry and homology regime.
- **Implementation:** Softmax gating of V0, G4, and H5 using 27 WT-only biophysical regime descriptors.
- **Results on Familiar Complexes:** Achieved $R^2 = \mathbf{+0.5498}$, $\text{MAE} = \mathbf{0.6737}$ Å, Pearson $r = \mathbf{+0.7442}$, and Spearman $\rho = \mathbf{+0.6640}$ (48.3% error reduction over Zero-Change).

### Stage 23–24: Final Governance & Complete $\Delta\Delta G$ Decoupling
- **Purpose:** Rigorously test whether structural representations could resolve literature $\Delta\Delta G$ assay noise.
- **Outcome:** Proven impossible without oracle knowledge of experimental conditions. Governance decision made to permanently decommission $\Delta\Delta G$ and standardize all repository development on direct 3D structural perturbation modeling.

### Canonical Reset & Interactive 3D Workstation (Structure Lab)
- **Purpose:** Build a production-grade, interactive scientific workstation implementing the canonical structural models and real 3D visualization.
- **Implementation:**
  - Modern FastAPI backend (`back-end/main.py`) serving live PDB ingestion, interface interaction calculations, and specialist model inference.
  - React/TypeScript/Vite frontend (`front-end/`) featuring the Mol* 3D molecular viewer.
  - Zero-blue, pure black cinematic scientific theme (`#000000`, charcoal, electric lime `#D7FF3F`, metallic amber `#FFB800`).
  - Rock-solid 3D Mol* canvas with trackball mouse rotation, zoom, pan, residue inspection reticle, and representation switching (Cartoon, Ball & Stick, Sticks, Wireframe, Surface, Spacefill).

---

## 3. Comprehensive Model Comparison Across Tasks

Evaluation was performed under strict zero-leakage cross-validation across two regimes:
1. **WT-Complex Held-Out (5 Folds):** Tests performance on novel mutations within familiar or homologous complexes.
2. **Sequence-Family Held-Out (8 Folds):** Tests strict out-of-distribution transfer to completely unseen protein families.

### Canonical Performance Table

| Generalization Regime | Target Physical Quantity | Column Name | Units | Best Selected Model | Best MAE | 95% Bootstrap CI | Best $R^2$ | Best Pearson $r$ | Best Spearman $\rho$ | Zero-Change MAE | Rel. Error Reduction | AUROC |
| :--- | :--- | :--- | :---: | :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **WT-Complex** | Net Contact Change | `delta_contacts` | count | **Model M1 (Optimized GBDT)** | **9.14** | [7.99, 10.31] | +0.2125 | +0.4717 | +0.2873 | 10.24 | +10.7% | — |
| **WT-Complex** | Contacts Lost | `contacts_lost` | count | **Baseline B2 (Chemistry Ridge)** | **2.32** | [1.62, 3.12] | +0.3295 | +0.5748 | +0.6883 | 2.96 | +21.5% | — |
| **WT-Complex** | Contacts Gained | `contacts_gained` | count | **Baseline B2 (Chemistry Ridge)** | **2.20** | [1.50, 3.00] | +0.3284 | +0.5734 | +0.7000 | 2.68 | +17.8% | — |
| **WT-Complex** | Net HBond Change | `delta_hbonds` | count | **Baseline B0 (Zero Change)** | **4.12** | [3.59, 4.65] | 0.0000 | 0.0000 | 0.0000 | 4.12 | 0.0% | — |
| **WT-Complex** | HBonds Lost | `hbonds_lost` | count | **Baseline B2 (Chemistry Ridge)** | **10.49** | [8.71, 12.35] | -0.1855 | +0.0842 | +0.3057 | 17.16 | +38.9% | — |
| **WT-Complex** | HBonds Gained | `hbonds_gained` | count | **Model M1 (Optimized GBDT)** | **11.95** | [10.03, 13.90] | +0.2098 | +0.5101 | +0.6364 | 20.22 | +40.9% | — |
| **WT-Complex** | Interface Buried Area ($\Delta\text{BSA}$) | `delta_bsa` | Å² | **Model M1 (Optimized GBDT)** | **3,283.69** | [2259.5, 4342.5] | **+0.7463** | **+0.8813** | +0.1784 | 5,100.27 | **+35.6%** | — |
| **WT-Complex** | Mutation Site $\Delta\text{SASA}$ | `delta_mut_res_sasa` | Å² | **Model M1 (Optimized GBDT)** | **9.73** | [7.71, 11.90] | **+0.4187** | **+0.6583** | +0.5450 | 15.04 | **+35.3%** | — |
| **WT-Complex** | Internal Deformation (8 Å) | `internal_deformation_8A` | Å | **Model R3 (Router Ensemble)** | **0.6737** | [0.5839, 0.7674] | **+0.5498** | **+0.7442** | **+0.6640** | 1.3025 | **+48.3%** | — |
| **WT-Complex** | Interface RMSD | `interface_rmsd` | Å | **Baseline B3 (Geometry Ridge)** | **8.74** | [7.02, 10.63] | **+0.7601** | **+0.8827** | +0.6919 | 18.99 | **+54.0%** | — |
| **WT-Complex** | Aligned Cα Displacement | `ca_displacement_aligned` | Å | **Baseline B2 (Chemistry Ridge)** | **0.2418** | [0.2113, 0.2735] | **+0.4070** | **+0.6396** | **+0.5840** | 0.5747 | **+57.9%** | — |
| **WT-Complex** | Global Backbone RMSD | `global_bb_rmsd` | Å | **Model M1 (Optimized GBDT)** | **0.3465** | [0.3010, 0.3911] | **+0.6379** | **+0.7996** | **+0.7009** | 0.8690 | **+60.1%** | — |
| **WT-Complex** | Cα–Phosphate Distance Shift | `delta_ca_phosphate_dist` | Å | **Model M1 (Optimized GBDT)** | **0.5069** | [0.4111, 0.6179] | +0.1673 | +0.4371 | +0.1981 | 0.5998 | +15.5% | — |
| **WT-Complex** | Major Groove Width Shift | `delta_major_groove_width` | Å | **Baseline B0 (Zero Change)** | **0.2942** | [0.1638, 0.5037] | 0.0000 | 0.0000 | 0.0000 | 0.2942 | 0.0% | — |
| **WT-Complex** | Minor Groove Width Shift | `delta_minor_groove_width` | Å | **Baseline B0 (Zero Change)** | **0.3499** | [0.2066, 0.5540] | 0.0000 | 0.0000 | 0.0000 | 0.3499 | 0.0% | — |
| **WT-Complex** | Pair-Level Contact Loss Flag | `has_contact_loss` | binary | **Baseline B2 (Chemistry LR)** | — | — | — | — | — | — | — | **0.9881** |
| **WT-Complex** | Pair-Level Contact Gain Flag | `has_contact_gain` | binary | **Baseline B2 (Chemistry LR)** | — | — | — | — | — | — | — | **0.9921** |
| **Unseen Family** | Internal Deformation (8 Å) | `internal_deformation_8A` | Å | **Model V0 (Structure-ViT)** | **0.8561** | [0.7362, 0.9907] | **+0.2409** | **+0.5293** | **+0.5427** | 1.3025 | **+34.3%** | — |
| **Unseen Family** | Aligned Cα Displacement | `ca_displacement_aligned` | Å | **Baseline B2 (Chemistry Ridge)** | **0.2894** | [0.2523, 0.3278] | +0.1524 | +0.4130 | +0.4940 | 0.5747 | **+49.6%** | — |
| **Unseen Family** | HBonds Lost | `hbonds_lost` | count | **Model M1 (Optimized GBDT)** | **10.90** | [9.43, 12.39] | -0.0018 | +0.2813 | +0.4389 | 17.16 | +36.5% | — |
| **Unseen Family** | Interface RMSD | `interface_rmsd` | Å | **Baseline B3 (Geometry Ridge)** | **12.17** | [9.98, 14.09] | **+0.6496** | **+0.8153** | +0.7237 | 18.99 | +35.9% | — |
| **Unseen Family** | Global Backbone RMSD | `global_bb_rmsd` | Å | **Model M1 (Optimized GBDT)** | **0.5589** | [0.4802, 0.6568] | -0.1425 | +0.0897 | +0.0742 | 0.8690 | +35.7% | — |

---

## 4. Residue-Pair Edge Remodeling Benchmark ($N = 35,561$ Edges)

Evaluating contact remodeling at the individual residue-pair interface edge level ($d \le 12$ Å):

| Target Physical Remodeling | Model Architecture | Sample Size ($N$) | Prevalence | AUROC | AUPRC | Brier Score | Expected Calib. Error | F1 Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Contact Loss Edge** | Model H5 (Tabular GBDT) | 35,561 | 23.71% | 0.9054 | 0.6368 | 0.1048 | 0.0331 | 0.6485 |
| **Contact Loss Edge** | **Model G4 (Geometry-ViT)** | **35,561** | **23.71%** | **0.9196** | **0.6960** | **0.0992** | **0.0346** | **0.6873** |
| **Contact Loss Edge** | Hurdle Ensemble (G4 + H5) | 35,561 | 23.71% | 0.9141 | 0.6733 | 0.1000 | 0.0294 | 0.6833 |
| **Contact Gain Edge** | Model H5 (Tabular GBDT) | 35,561 | 3.48% | 0.8722 | 0.2035 | 0.1358 | 0.2148 | 0.1963 |
| **Contact Gain Edge** | **Model G4 (Geometry-ViT)** | **35,561** | **3.48%** | **0.8907** | **0.2594** | **0.0950** | **0.1492** | **0.2593** |
| **Contact Gain Edge** | Hurdle Ensemble (G4 + H5) | 35,561 | 3.48% | 0.8865 | 0.2462 | 0.1110 | 0.1820 | 0.2374 |

---

## 5. Model Portfolio & Winning Models by Target Task

| Task / Target Area | Selected Winning Model | Model Family | Saved Artifact / Implementation Location | Core Operational Rationale |
| :--- | :--- | :--- | :--- | :--- |
| **Internal Deformation ($\delta_{\text{int}}$, Familiar)** | **Model R3 (Router)** | Softmax Gating Ensemble | `back-end/main.py` + `results/best_models/` | Softmax gating of V0, G4, and H5 over 27 WT-only biophysical regime descriptors achieves $R^2 = +0.5498$, $\text{MAE} = 0.6737$ Å. |
| **Internal Deformation ($\delta_{\text{int}}$, Unseen Families)** | **Model V0 (Structure-ViT)** | Radial Hierarchy Transformer | `scripts/stage20/004_vit_models.py` | Radial positional hierarchy (P2 encoding) prevents overfitting complex-specific topology; achieves $R^2 = +0.2409$ on unseen sequence families. |
| **Edge Remodeling (Loss & Gain)** | **Model G4 (Geometry-ViT)** | Relative Distance Attention ViT | `scripts/stage21/006_geometry_vit_models.py` | Relative Euclidean distance self-attention achieves state-of-the-art contact-loss $\text{AUROC} = 0.9196$ and contact-gain $\text{AUROC} = 0.8907$. |
| **Tabular Structural Regression ($\Delta\text{BSA}$, SASA, RMSD)** | **Model M1 / Model H5** | HistGradientBoosting | `results/best_models/stage19_trained_h5_models.pkl` | 76 multiscale features explain $74.6\%$ of $\Delta\text{BSA}$ variance and reduce global backbone RMSD error by $60.1\%$. |
| **Aligned Cα Displacement** | **Baseline B2** | Regularized Chemistry Ridge | `scripts/structural/canonical_structural_benchmark.py` | Physical chemistry deltas (volume, charge, hydrophobicity) predict localized Cα motion with $\text{MAE} = 0.2418$ Å ($57.9\%$ reduction). |
| **Interface RMSD** | **Baseline B3** | Regularized Geometry Ridge | `scripts/structural/canonical_structural_benchmark.py` | Local distance-to-DNA and neighbor density features predict interface RMSD with $R^2 = +0.7601$, Pearson $r = +0.8827$. |
| **DNA Major/Minor Groove Widths** | **Baseline B0** | Zero-Change Rigid Baseline | `scripts/structural/canonical_structural_benchmark.py` | Point mutations rarely deform rigid B-DNA helices beyond experimental crystallographic noise floor ($\sim 0.25$ Å). Baseline MAE $0.29$ Å. |
| **Net $\Delta\text{HBonds}$ Count** | **Baseline B0** | Zero-Change Rigid Baseline | `scripts/structural/canonical_structural_benchmark.py` | Discrete integer cancellation centers net change tightly at zero; continuous regression overfits noise. |

---

## 6. Components Retained vs Retired

### 6.1 Preserved Components (Active Pipeline)
- **Active Backend:** `back-end/main.py` serving `/api/health`, `/api/examples`, `/api/structure/fetch/{pdb_id}`, `/api/structure/upload`, `/api/structure/interactions`, `/api/mutation/validate`, `/api/predict`, and `/api/models/status`.
- **Active Frontend:** `front-end/` React 18, TypeScript, Vite application featuring Mol* 3D WebGL viewer against pure black background, full trackball mouse rotation, residue inspection reticle, and representation controls.
- **Winning Model Registry:** `results/best_models/model_registry.json` with serialized H5 models (`stage19_trained_h5_models.pkl`), specifications, and regime descriptors.
- **Canonical Deliverables:** `final/reports/CANONICAL_STRUCTURAL_PERTURBATION_REPORT.md`, `final/tables/` comparison tables, and `final/figures/`.
- **Canonical Benchmark Script:** `scripts/structural/canonical_structural_benchmark.py` generating all cross-validation tables.
- **Core Verification Tests:** `tests/test_webapp_backend.py` (12 tests) and `tests/structural/` (224 tests).
- **Core Datasets:** `data/structural/` experimental safe pairs ($N = 303$), target annotations ($N = 298$), and edge dataset ($N = 35,561$).

### 6.2 Retired Components
- **All $\Delta\Delta G$ Optimization Workflows:** Thermodynamic free energy prediction scripts and literature ddG tables are permanently decoupled from active development.
- **Unreconciled Intermediate Stage Checkpoints:** Non-winning intermediate model weights and duplicate stage logs from experimental sweeps.
- **Legacy Tier C Computational Datasets:** Rigid backbone fixed computational structures excluded from active benchmark training due to artificial zero-deformation bias.
