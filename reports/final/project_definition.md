# Project Definition: Machine Learning Prediction of Mutation-Induced Structural Perturbations in Protein–DNA Interfaces

**Status:** Scientific Results Frozen (Stage 10/11)  
**Frozen Benchmark Manifest:** `data/structural/frozen_benchmark_manifest_stage10.csv` (`51db0fa2dd31`)  
**Repository:** `protein-dna-ddg-prediction` (Historical title; active scope: structural perturbations)  

---

## 1. Scientific Problem

Predict single-point mutation-induced 3D structural and interface perturbations in macromolecular protein–DNA complexes directly from:
1. The **wild-type (WT) experimental crystal structure** (coordinates, contacts, hydrogen bonds, and local geometric environment)
2. The **mutation identity** (wild-type residue, chain, sequence position, and mutant residue)

**Inference Requirement:** The prediction must operate **without requiring the mutant structure, mutant coordinates, or experimental post-mutation geometry** at inference time.

---

## 2. Main Physical Outputs

The active structural perturbation modeling system predicts eight biophysically interpretable target representations:

1. **$\Delta\text{Contacts}$:** Net change in intermolecular protein–DNA heavy-atom contacts within a $4.5\text{ \AA}$ distance threshold:
   $$\Delta C = C_{\text{WT}} - C_{\text{MUT}}$$
2. **$\Delta\text{HBonds}$:** Net change in intermolecular hydrogen bonds satisfying donor–acceptor distance $\le 3.5\text{ \AA}$ and angle $\ge 120^\circ$:
   $$\Delta H = H_{\text{WT}} - H_{\text{MUT}}$$
3. **Edge Contact-Loss:** Binary classification of whether an existing WT intermolecular protein–DNA contact edge breaks upon mutation ($\text{contact}_{\text{MUT}} = 0$). Evaluated via AUROC and Brier score.
4. **Edge Contact-Gain:** Binary classification of whether a new intermolecular contact edge forms upon mutation ($\text{contact}_{\text{WT}} = 0$, $\text{contact}_{\text{MUT}} = 1$). Evaluated via AUROC.
5. **Internal Deformation ($\delta_{\text{int}}$ / C$\alpha$ Displacement):** Local structural rearrangement relative to spatial neighbors, measured by per-residue mean C$\alpha$ displacement (in \AA) after optimal rigid-body superposition.
6. **DNA Major Groove Change ($\Delta w_{\text{groove}}$):** Alteration in DNA major groove width (in \AA) computed from sugar–phosphate backbone atom geometry at the mutation-adjacent base step.
7. **Local Pairwise-Distance Perturbation Field ($\Delta d_{ij}$):** Signed and absolute changes in pairwise distances ($d_{ij}^{\text{MUT}} - d_{ij}^{\text{WT}}$) across spatial shells ($0\text{--}4\text{ \AA}$, $4\text{--}8\text{ \AA}$, $8\text{--}12\text{ \AA}$, $12\text{--}16\text{ \AA}$, $>16\text{ \AA}$).
8. **Ensemble Disagreement Uncertainty:** Multi-channel uncertainty combining specialist model disagreement and variance across cross-validation folds.

---

## 3. Explicit Non-Goals

To maintain rigorous scientific boundary conditions and prevent metric conflation, the following objectives are explicitly excluded:

1. **Binding Free Energy ($\Delta\Delta G$) is NOT an Active Prediction Target:**  
   Experimental $\Delta\Delta G$ measurements in the literature conflate heterogeneous assay conditions (EMSA, SPR, ITC, fluorescence anisotropy, temperature, pH, salt concentrations) and thermodynamic ensemble averages. The project focuses exclusively on direct 3D structural perturbation prediction.
2. **Binding Affinity is NOT the Primary Task:**  
   Affinity prediction models, scoring functions, and thermodynamic ranking tasks are decommissioned.
3. **Raw Global Coordinate Displacement is NOT Treated as Sole Structural Truth:**  
   Global Cartesian RMSD is confounded by rigid-body rotational artifacts and lever-arm domain motions in large complexes. Structural modeling emphasizes internal distance invariants and local perturbation fields.
4. **Strict $<30\%$ Sequence-Zero-Shot Generalization is UNPROVEN:**  
   Extensive sequence identity auditing demonstrated that all 12 experimental co-crystal test complexes in the benchmark share $38.27\%\text{--}98.68\%$ sequence identity to training candidates. Therefore, claims of strict sequence-zero-shot generalization are unsupported by the available experimental data. The demonstrated generalization regime is **Complex-Unseen structural generalization** (generalizing to unseen macromolecular crystal structures).
