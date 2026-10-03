# PROJECT HISTORY: FROM BINDING FREE ENERGY TO DIRECT STRUCTURAL PERTURBATION PREDICTION

**Project:** Machine Learning Prediction of Mutation-Induced Structural Perturbations in Protein–DNA Interfaces  
**Repository:** `protein-dna-ddg-prediction` (Historical Name)  
**Main Focus:** Direct 3D Structural & Interface Perturbation Modeling  

---

## 1. Original Objective: Binding Free Energy ($\Delta\Delta G$) Prediction

The project initially aimed to predict single-point mutation-induced binding free energy changes ($\Delta\Delta G$ in kcal/mol) in protein–DNA complexes using 3D convolutional neural networks (3D CNNs), multimodal graph networks, and thermodynamic feature engineering. The benchmark comprised 976 experimental mutations across 93 complexes ($SST = 1444.0118$).

### Key Bottlenecks Identified in the $\Delta\Delta G$ Pipeline:
1. **Severe Experimental Noise & Assay Heterogeneity:** Literature-curated $\Delta\Delta G$ measurements conflate different buffer conditions, temperatures, pH, ionic strengths, and experimental detection methods (e.g., EMSA, SPR, ITC, fluorescence anisotropy).
2. **Structural Blindness of Thermodynamic Ensembles:** Models predicting a scalar free energy value were unable to distinguish between local hydrogen-bond loss, major groove conformational adjustments, and global quaternary rearrangement.
3. **Severe Generalization Ceilings:** Models evaluated on completely unseen macromolecular complexes struggled to beat simple baselines or exhibited high sensitivity to single outlier complexes.

---

## 2. The Scientific Transition: Direct Structural Perturbation Prediction

In Stage 2, the scientific roadmap was fundamentally restructured. Rather than forcing models to learn an indirect, noisy thermodynamic scalar ($\Delta\Delta G$), the project shifted to predicting the **physical structural changes directly induced by the mutation**:

$$\boxed{\text{Wild-Type 3D Structure} + \text{Mutation Identity} \longrightarrow \text{Mutation-Induced Structural Perturbation Field}}$$

### Physical Structural Targets Defined:
1. **$\Delta\text{Contacts}$:** Net change in atomic contacts ($< 4.5$ Å) between protein and DNA.
2. **$\Delta\text{HBonds}$:** Net change in intermolecular hydrogen bonds ($< 3.5$ Å, favorable donor-acceptor geometry).
3. **Contact Remodeling States:** Discrete binary indicators for interface contact-loss and contact-gain.
4. **Coordinate Displacement & Internal Deformation:** Atomic displacement of C$\alpha$ positions and local strain relative to nearest spatial neighbors ($\delta_{\text{int}}$).
5. **DNA Major Groove Geometry:** Quantitative variations in major groove width and phosphate backbone repositioning.

---

## 3. Progression Across Stages

### Stage 4: Local Perturbation Field & Contact-Edge Prediction
- **Focus:** Transition from whole-complex aggregate prediction to local node/edge perturbation modeling.
- **Key Discovery:** Uncovered that Stage 3 mutation-site contact-loss ($F1 = 1.000$) was a target-alias tautology caused by incorrect contact-set bookkeeping. Corrected net contact-loss test F1 was established at $0.788$.
- **Finding:** Distance decay physics confirmed that structural perturbation decays exponentially with distance from the mutation site ($R^2 = 0.94$).

### Stage 5: Mechanism-Aware Structural Perturbation & Noise-Robust Learning
- **Focus:** Incorporating biophysical mechanism routing (polar, hydrophobic, electrostatic, steric, DNA backbone) and two-stage hurdle modeling.
- **Key Discovery:** Two-stage Edge Hurdle Classifier on physical interface edges achieved **0.8803 AUROC** for contact loss and **0.7170 AUROC** for contact gain.
- **Finding:** Raw C$\alpha$ displacement correlation was negative ($r_s = -0.2719$) due to whole-complex rigid lever-arm rotational artifacts during superimposition.

### Stage 6: Multiscale Geometric Representations & Decomposition Diagnostics
- **Focus:** Multiscale RBF geometric features, neighbor-relative internal deformation ($\delta_{\text{int}}$), and frozen-test evaluation.
- **Mixed Results:** Continuous contact remodeling improved significantly ($\Delta\text{Contacts}$ Spearman $= +0.3396$, RMSE $= 115.09$; internal deformation $r_s = +0.2115$). However, classification regressed because models were applied directly to macro complex-level aggregates rather than physical interface edges.

### Stage 7: Target-Specific Specialist Ensembling & Tradeoff Resolution
- **Focus:** Resolving the regression/classification tradeoff via dedicated specialist models (T1 Contact, T2 HBond, T3 Deformation, T4 DNA Geometry).
- **Achievements:**
  - Recovered edge-level contact-loss AUROC = **0.8803** and contact-gain AUROC = **0.7170**.
  - Maintained $\Delta\text{Contacts}$ Spearman = **+0.3396** (RMSE = 115.09) and $\Delta\text{HBonds}$ Spearman = **+0.4931** (RMSE = 47.65).
  - Maintained internal deformation Spearman = **+0.2115** and DNA groove change Spearman = **+0.3237**.
  - Identified `1OUQ` (a massive homotetrameric complex with 466 interface contacts) as the primary contributor to global RMSE.

---

## 4. Stage 8 Objectives: Repository Consolidation & Oligomeric Generalization

Stage 8 completes the repository consolidation:
1. **Complete Removal of Active $\Delta\Delta G$ Material:** Purged all obsolete legacy scripts, models, and test benches from the active tree. All historical code remains fully archived in Git commits (`43c3e3763` and prior).
2. **Clean Project Structure:** Established distinct directories for stage results, canonical reports, and final figures.
3. **Scientific Development:** Attacking the macro-scale error inflation on massive oligomers (`1OUQ`) via size-invariant representations, interface-density normalization, structural regime specialization, and local pairwise distance perturbation ($\Delta d_{ij}$).
