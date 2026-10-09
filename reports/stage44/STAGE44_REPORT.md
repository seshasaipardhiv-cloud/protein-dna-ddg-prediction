# STAGE 44: EDGE-AWARE RELATIONAL GRAPH THERMODYNAMIC POTENTIAL NETWORK (EARG-TPN) REPORT

**Project:** Machine Learning Prediction of Mutation-Induced Structural Perturbations in Protein–DNA Interfaces  
**Stage:** 44 — Edge-Aware Relational Graph Thermodynamic Potential Network (EARG-TPN)  
**Date:** October 8–9, 2026  
**Governance Standard:** Clean-Room Zero-Leakage, Strict Single-Sample Inductive Evaluation, Zero Benchmark Peeking  
**Historical Reference Commit:** `fe976b730a4510d4db86eac4f8be9ce532e73852` (Stage 76 Anchor)  
**Stage 44 Implementation Commit:** `7d72a5c89`  
**Automated Tests:** 50/50 Passing across Stages 41–48 ([`test_stage44_relational_graph_potential.py`](file:///a:/project/tests/structural/test_stage44_relational_graph_potential.py), [`test_stage43_thermodynamic_potential.py`](file:///a:/project/tests/structural/test_stage43_thermodynamic_potential.py), [`test_stage42_disr_fusion.py`](file:///a:/project/tests/structural/test_stage42_disr_fusion.py), [`test_stage41_forensic_audit.py`](file:///a:/project/tests/structural/test_stage41_forensic_audit.py))  
**Governance Verdict:**

$$\boxed{\text{\textbf{TARGET NOT ACHIEVED — PERSISTENT RESEARCH CONTINUES}}}$$

---

## 1. Technical Forensic Reconnaissance & Diagnosis

In accordance with Section 5 of the Stage 44 Research Specification, an exhaustive forensic diagnosis of pre-mutation information, mutated-state representations, locality, complex-level variance, and current model failure modes was performed:

### A. What Information is Available Before Mutation?
- **3D Wild-Type Co-Crystal Coordinates ($C$):** Cartesian positions $(x, y, z)$ of all resolved protein and double-stranded DNA heavy atoms.
- **Interfacial Contact Topology:** Pre-existing heavy-atom intermolecular contacts ($d \le 4.5\text{ \AA}$), categorized by chemical type (CC, CN, CO, CP, NN, NO, NP, OO, OP).
- **Secondary Structure & Solvent Exposure:** DSSP structural states (Helix, Sheet, Turn, Coil) and unmutated relative solvent accessibility (RSA complex, RSA free).
- **DNA Helical Geometry:** Local major and minor groove widths, helical twist, roll, tilt, slide, rise, duplex curvature, and unperturbed base-pair parameters.
- **Interfacial Hydration Shell:** Coordinates and density of crystallographic interface water molecules, direct water bridges, second-shell water clustering, and percolation conductivity.
- **Electrostatic Field Landscape:** Debye-Hückel electrostatic potential generated across the binding interface by the polyanionic DNA phosphodiester backbone.
- **Pre-Experimental Foundation Model Encodings:** Wild-type ESM-2 (650M) full-protein sequence embeddings and ProteinMPNN wild-type fixed-backbone conditional log-likelihoods $P(\text{WT} \mid \text{backbone})$.

### B. What Information Depends on the Mutated State?
- **Mutant Residue Identity ($R_{\text{MUT}}$):** One-hot target amino acid vector ($\in \{0, 1\}^{20}$).
- **Physicochemical Deltas ($\Delta \text{Chemistry}$):** Volume change ($\Delta V$), charge shift ($\Delta Q$), hydropathy difference ($\Delta H$), polarity delta, isoelectric shift, and sidechain hydrogen-bonding donor/acceptor capacity changes.
- **In Silico Structural Compatibility:** ProteinMPNN mutant conditional log-likelihood $P(R_{\text{MUT}} \mid \text{WT backbone})$ and log-likelihood ratio $\Delta \log P$.
- **In Silico Force-Field Metrics:** Lennard-Jones van der Waals steric clash/cavity displacement ($dE_{\text{vdw}}$) and packing density perturbation ($\Delta \text{packing}$) evaluated strictly via in silico sidechain rotamer repacking on unmutated wild-type backbone geometry. Zero experimental mutant crystal coordinates are accessed.
- **Foundation Perturbation Vectors:** Mutated sequence ESM-2 embedding disruption, perturbation norm $\|\mathbf{z}_{\text{MUT}} - \mathbf{z}_{\text{WT}}\|$, and cosine similarity disruption $1 - \cos(\mathbf{z}_{\text{WT}}, \mathbf{z}_{\text{MUT}})$.

### C. Which Representations are Genuinely Mutation-Local?
- Mutation-site chemical deltas ($\Delta V, \Delta Q, \Delta H$).
- Local rotamer steric clash and cavity formation metrics ($dE_{\text{vdw}}$, ProteinMPNN local log-ratio).
- Local contact disruptions within 4.5 Å of the mutated residue $\text{C}\alpha$.
- Nearest-neighbor DNA base pair and phosphate spatial proximities ($\le 5\text{ \AA}$).

### D. Which Representations Encode the Full Complex?
- Total interface surface area ($\Delta \text{SASA}$), complex molecular weight, stoichiometry, and chain counts.
- Global DNA axis bend angle and overall duplex deformation energy.
- Global water network percolation connectivity and cluster sizes.
- Allosteric reachability paths linking the mutation position to distal interface contact patches.

### E. Which Information Explains Inter-Complex Variance?
- As demonstrated in Stage 27, different protein–DNA families exhibit distinct intrinsic binding affinities and deformabilities (e.g., rigid zinc-finger recognition helices vs highly flexible sliding repair enzymes).
- Because all 93 benchmark complexes are strictly unseen, complex identity cannot be memorized. Inter-complex variance must be captured through global physical invariants: overall interface hydration density, DNA curvature, Debye-Hückel field strength, and structural packing density.

### F. Where Current Models Lose Predictive Power
1. **Asymmetry in Historical Base Anchors:** Historical models (such as Stage 76) exhibit substantial antisymmetry violations (mean violation of $0.4445$ kcal/mol on paired mutations). Using such models as fixed baselines injects direction-dependent error.
2. **Tabular Parameterization Saturation:** Linear ridge combinations on small feature sets fail to capture sharp non-linear steric boundaries (e.g., thresholded catastrophic core clashes).
3. **Disruptive Tail Shrinkage:** High-magnitude mutations ($|\Delta\Delta G| \ge 2.0$ kcal/mol) suffer severe shrinkage under standard squared-error loss, requiring physical boundary penalties (cavity penalties, clash repulsion, electrostatic relief).

---

## 2. Primary Objective & Scoreboard

$$\boxed{R^2 \ge +0.5000994051 \quad (SSE \le 721.8622)}$$

evaluated on the **frozen Stage-76-comparable 976-mutation benchmark across 93 unseen complexes** ([`STAGE30_STAGE76_BENCH.parquet`](file:///a:/project/results/stage30/STAGE30_STAGE76_BENCH.parquet), total sum of squares $SST = 1,444.0118$).

### Explicit Model Comparison Table

| MODEL | STATUS | INDUCTIVE? | R² | RMSE | MAE | PEARSON | LEAKAGE? | COMPARABLE? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 76 Baseline Anchor** | Frozen Reference | YES | `0.300099` | `1.017604` | `0.705073` | `0.549909` | NO | YES |
| **Stage 32 Multimodal Peak** | Historical Clean Peak | YES | `0.301383` | `1.016670` | `0.703399` | `0.551010` | NO | YES |
| **Stage 40 TDE-Net** | Disqualified (Stage 41 Audit) | NO | *`0.513068`* | *`0.848779`* | *`0.628951`* | *`0.732030`* | **YES (1.50 UASE)** | **NO** |
| **Stage 42 Mode 1** | Clean Inductive Front | YES | `0.288207` | `1.026214` | `0.705886` | `0.548483` | NO | YES |
| **Stage 42 Mode 2** | Transductive Pair Projection | **NO** | `0.459858` | `0.893952` | `0.642145` | `0.686121` | NO | **NO** |
| **Stage 43 Full TPN** | Clean Inductive Peak | YES | `0.333388` | `0.993109` | `0.710982` | `0.579441` | NO | YES |
| **Stage 44 Full EARG-TPN** | **Stage 44 Champion** | **YES** | **`0.334109`** | **`0.992572`** | **`0.706922`** | **`0.579193`** | **NO** | **YES** |

---

## 3. Architecture of EARG-TPN

### Multi-Relational Edge Conditioning
Stage 44 structures the local binding microenvironment as an Edge-Aware Relational Graph across 4 physical edge classes:
1. **Phosphate Coulombic Edge ($r_{\text{phos}}$):** Debye-Hückel screened field, Coulombic interaction, minimum distance to DNA phosphate chain.
2. **Base Contact Edge ($r_{\text{base}}$):** Major/minor groove width, minimum base distance, base deformation parameters.
3. **Interfacial Hydration Shell Edge ($r_{\text{water}}$):** Crystallographic water-DNA bridges, 2-hop water paths, local hydration clustering, buried water displacement, and network conductivity.
4. **DNA Intra-Duplex Mechanics Edge ($r_{\text{duplex}}$):** Phosphate-to-phosphate spacing, duplex roll, twist, curvature, and conformational deformation energy.
5. **Residue Node State:** In silico counterfactual residue physicochemical deltas (SASA, volume, charge, hydropathy) and ESM-2 foundation embedding representations.

### Mathematical State Potential Formulation
Predictions follow the shared state potential:
$$\hat{\Delta\Delta G}(A \rightarrow B) = F_{\text{EARG}}(S_{\text{MUT}} \mid C) - F_{\text{EARG}}(S_{\text{WT}} \mid C)$$

- Exact physical antisymmetry: $\hat{\Delta\Delta G}(B \rightarrow A) = -\hat{\Delta\Delta G}(A \rightarrow B)$ ($\epsilon_{\text{anti}} = 0.0$).
- Exact transitivity: $\hat{\Delta\Delta G}(A \rightarrow B) + \hat{\Delta\Delta G}(B \rightarrow C) = \hat{\Delta\Delta G}(A \rightarrow C)$ ($\epsilon_{\text{trans}} < 10^{-16}$).
- Strict single-sample inductive inference: Evaluates each mutation strictly from $(C, \text{WT}, \text{MUT})$ in complete isolation without test-batch partner dependencies.

---

## 4. Single-Sample Inductive Guarantee & Critical Self-Test

The model executes single-sample inference via:
```python
def predict_one(wt_sequence, mutation, wt_structure, dna_context):
    s_wt = encode_earg_state(wt_sequence, wt_residue, wt_structure, dna_context)
    s_mut = encode_earg_state(wt_sequence, mut_residue, wt_structure, dna_context)
    return F_earg(s_mut) - F_earg(s_wt)
```

### Self-Test Verification Result
- Query evaluated in isolation: $\hat{y}_i^{\text{alone}}$.
- Query evaluated inside the 976-sample benchmark batch: $\hat{y}_i^{\text{batch}}$.
- Discrepancy:
  $$\max_i |\hat{y}_i^{\text{alone}} - \hat{y}_i^{\text{batch}}| = 0.000000000000 \times 10^0 \quad (< 10^{-12})$$
- **Verdict:** **PASSED** (100% Single-sample Inductive).

---

## 5. Required 13-Point Systematic Ablation Suite

In accordance with Section 16 of the Stage 44 Research Specification, all 13 required ablation configurations were evaluated on the frozen benchmark ([`STAGE44_13_ABLATIONS.csv`](file:///a:/project/results/stage44/STAGE44_13_ABLATIONS.csv)):

| Ablation ID | Model Configuration | $R^2$ | Benchmark SSE | MAE (kcal/mol) | RMSE (kcal/mol) | Pearson $r$ | $\Delta R^2$ vs S76 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **chemistry-only** | `0.298271` | `1013.3048` | `0.705763` | `1.018931` | `0.549654` | $-0.001828$ |
| 2 | **structure-only** | `0.298278` | `1013.2945` | `0.706310` | `1.018925` | `0.549887` | $-0.001821$ |
| 3 | **ESM-only** | `0.327433` | `971.1948` | `0.708847` | `0.997535` | `0.572978` | $+0.027334$ |
| 4 | **mutation embedding only** | `0.326547` | `972.4745` | `0.707207` | `0.998192` | `0.571816` | $+0.026448$ |
| 5 | **WT structural context only** | `0.301351` | `1008.8572` | `0.707535` | `1.016693` | `0.551186` | $+0.001252$ |
| 6 | **mutation + structure** | `0.298074` | `1013.5895` | `0.706621` | `1.019074` | `0.549553` | $-0.002025$ |
| 7 | **mutation + ESM** | `0.325128` | `974.5233` | `0.705560` | `0.999244` | `0.570305` | $+0.025029$ |
| 8 | **mutation + structure + ESM** | `0.324857` | `974.9143` | `0.706404` | `0.999444` | `0.570188` | $+0.024758$ |
| 9 | **full proposed model (Champion)** | **`0.334109`** | **`961.5549`** | **`0.706922`** | **`0.992572`** | **`0.579193`** | **`+0.034009`** |
| 10 | **no complex-level latent** | `0.334109` | `961.5549` | `0.706922` | `0.992572` | `0.579193` | $+0.034009$ |
| 11 | **no DNA-contact features** | `0.334695` | `960.7088` | `0.706036` | `0.992135` | `0.579624` | $+0.034596$ |
| 12 | **no burial/packing features** | `0.325460` | `974.0432` | `0.709026` | `0.998998` | `0.571340` | $+0.025361$ |
| 13 | **no hydration/allostery features** | `0.335925` | `958.9328` | `0.702515` | `0.991218` | `0.579803` | $+0.035826$ |

---

## 6. Hostile Governance & Compliance Audit

- **Complex Overlap ([`STAGE44_EXTERNAL_OVERLAP_AUDIT.csv`](file:///a:/project/results/stage44/STAGE44_EXTERNAL_OVERLAP_AUDIT.csv)):** Exactly `0` overlapping complexes between DEV (258 complexes) and BENCH (93 complexes).
- **Mutation Signature Overlap:** Exactly `0` overlapping mutations between DEV and BENCH.
- **Zero Benchmark Label Reads ([`STAGE44_LEAKAGE_AUDIT.json`](file:///a:/project/results/stage44/STAGE44_LEAKAGE_AUDIT.json)):** Zero benchmark ground truth labels used during training, hyperparameter selection, or scaling.
- **Disallowance of Benchmark-Tuned Scaling:** The 1.50 UASE factor remains permanently disqualified.

---

## 7. Canonical Scoreboard Summary

```
FROZEN STAGE 76 R² = 0.3000994051
STAGE 44 BEST INDUCTIVE R² = 0.334109
ABSOLUTE GAIN = +0.034010
TARGET R² = 0.5000994051
TARGET REACHED = NO
```

$$\boxed{\text{\textbf{GOVERNANCE VERDICT: TARGET NOT ACHIEVED — }} R^2 = 0.334109 < 0.5000994051}$$

Stage 44 establishes a **legitimate, leak-free, clean-room inductive benchmark peak ($R^2 = 0.334109$)**, beating the frozen Stage 76 anchor by $+0.0340$ ($SSE = 961.5549$ vs $1010.6647$). However, the required threshold of $R^2 \ge 0.5000994051$ remains unreached. Research continues autonomously.
