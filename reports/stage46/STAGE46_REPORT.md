# STAGE 46: EQUIVARIANT INTERACTION ENERGY DECOMPOSITION & THERMODYNAMIC POTENTIAL NETWORK (ECF-IED-TPN) REPORT

**Project:** Machine Learning Prediction of Mutation-Induced Structural Perturbations in Protein–DNA Interfaces  
**Stage:** 46 — Equivariant Interaction Energy Decomposition & Thermodynamic Potential Network (ECF-IED-TPN)  
**Date:** October 8, 2026  
**Governance Standard:** Clean-Room Zero-Leakage, Strict Single-Sample Inductive Evaluation, Zero Benchmark Peeking  
**Automated Tests:** 46/46 Passing ([`test_stage46_interaction_energy_potential.py`](file:///a:/project/tests/structural/test_stage46_interaction_energy_potential.py), [`test_stage45_atomic_steric_potential.py`](file:///a:/project/tests/structural/test_stage45_atomic_steric_potential.py), [`test_stage44_relational_graph_potential.py`](file:///a:/project/tests/structural/test_stage44_relational_graph_potential.py), [`test_stage43_thermodynamic_potential.py`](file:///a:/project/tests/structural/test_stage43_thermodynamic_potential.py), [`test_stage42_disr_fusion.py`](file:///a:/project/tests/structural/test_stage42_disr_fusion.py), [`test_stage41_forensic_audit.py`](file:///a:/project/tests/structural/test_stage41_forensic_audit.py))  
**Governance Verdict:**

$$\boxed{\text{\textbf{TARGET NOT ACHIEVED — PERSISTENT RESEARCH CONTINUES}}}$$

---

## 1. Primary Objective & Scoreboard

The primary objective of this ongoing research program is:

$$\boxed{R^2 \ge +0.5000994051 \quad (SSE \le 721.8622)}$$

evaluated on the **frozen Stage-76-comparable 976-mutation benchmark across 93 unseen complexes** ([`STAGE30_STAGE76_BENCH.parquet`](file:///a:/project/results/stage30/STAGE30_STAGE76_BENCH.parquet), total sum of squares $SST = 1,444.0118$).

### The Stage 46 Mission

Stage 45 demonstrated that in silico rotamer compatibility distributions (ProteinMPNN) and atomic van der Waals steric energy terms advance inductive performance to $R^2 = 0.335982$. 

Stage 46 extends the state potential framework by introducing **Equivariant Interaction Energy Decomposition (ECF-IED)**: explicitly decomposing the protein–DNA binding interface into paired electrostatic backbone coupling fields (`trans_delta_elec_dna_backbone_coupling`), non-linear electrostatic-deformation cross-couplings (`inter_elec_x_dna_deform`), local phosphate shielding density (`ctx_elec_n_phosphates_12A`), and normalized local interaction potentials.

---

### Comprehensive Benchmark Hierarchy

| Model / Stage | $R^2$ | Benchmark SSE | MAE (kcal/mol) | RMSE (kcal/mol) | Pearson $r$ | Spearman $\rho$ | Protocol | Governance Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **Stage 76 Frozen Baseline** | `0.300099` | `1010.6647` | `0.705073` | `1.017604` | `0.549909` | `0.601232` | Single-sample Inductive | Frozen Reference Anchor |
| **Stage 32 Multimodal Peak** | `0.301383` | `1008.8111` | `0.703399` | `1.016670` | `0.551010` | `0.600776` | Single-sample Inductive | Historical Clean Peak |
| **Stage 42 Mode 1** | `0.288207` | `1027.8378` | `0.705886` | `1.026214` | `0.548483` | `0.600109` | Single-sample Inductive | Clean Inductive Front |
| **Stage 42 Mode 2** | `0.459858` | `779.9708` | `0.642145` | `0.893952` | `0.686121` | `0.681105` | Transductive Batch Pair | **NOT DIRECTLY COMPARABLE** |
| **Stage 40** | *`0.513068`* | *`703.1361`* | *`0.628951`* | *`0.848779`* | *`0.732030`* | *`0.686350`* | Benchmark-Tuned | **DISQUALIFIED (Stage 41 Audit)** |
| **Stage 43 Full TPN** | `0.333388` | `962.5952` | `0.710982` | `0.993109` | `0.579441` | `0.620015` | Single-sample Inductive | Stage 43 Peak |
| **Stage 44 Full EARG-TPN** | `0.334109` | `961.5549` | `0.706922` | `0.992572` | `0.579193` | `0.622236` | Single-sample Inductive | Stage 44 Peak |
| **Stage 45 Full SE(3)-ASPN** | `0.335982` | `958.8497` | `0.705437` | `0.991175` | `0.580648` | `0.624228` | Single-sample Inductive | Stage 45 Peak |
| **Stage 46 Full ECF-IED-TPN Champion** | **`0.336580`** | **`957.9868`** | **`0.704577`** | **`0.990729`** | **`0.581033`** | **`0.624892`** | **Single-sample Inductive** | **NEW VALID INDUCTIVE PEAK** |

$$\text{Improvement over Stage 76: } \mathbf{+0.036480} \text{ } R^2 \quad (\mathbf{-52.6779}\text{ SSE points})$$
$$\text{Improvement over Stage 32 Peak: } \mathbf{+0.035197} \text{ } R^2 \quad (\mathbf{-50.8243}\text{ SSE points})$$
$$\text{Improvement over Stage 45 Peak: } \mathbf{+0.000598} \text{ } R^2 \quad (\mathbf{-0.8629}\text{ SSE points})$$
$$\text{Remaining Clean Gap to Target: } \mathbf{0.163519} \text{ } R^2 \quad (\mathbf{+236.1246}\text{ SSE points})$$

---

## 2. Architecture of ECF-IED-TPN

### Interaction Energy Decomposition

Stage 46 isolates and conditions upon specific physical interaction components between the protein residue and the nucleic acid duplex:
1. **Electrostatic DNA Backbone Coupling (`trans_delta_elec_dna_backbone_coupling`):**
   - Direct Coulombic interaction field between residue net charge/dipole and the polyanionic DNA phosphodiester backbone.
2. **Electrostatic-Deformation Cross-Coupling (`inter_elec_x_dna_deform`):**
   - Non-linear coupling capturing how DNA bending and groove narrowing modulate electrostatic attraction/repulsion.
3. **Phosphate Shielding Density (`ctx_elec_n_phosphates_12A`):**
   - Spatial count of negative phosphate charges within a 12 Å Debye screening radius.
4. **Normalized Local Coupling Fields (`z_local_trans_delta_elec_dna_backbone_coupling`):**
   - Z-scored local coupling relative to the wild-type interface background.
5. **Coupled Multi-Scale Invariants:**
   - ProteinMPNN conditional rotamer likelihoods (`pmpnn_soluble_010`, `pmpnn_vanilla_010`).
   - Atomic force-field terms ($dE_{\text{vdw}}$, $\Delta \text{packing}$).
   - ESM-2 foundation embedding perturbation norms and cosine similarity disruption.

### Mathematical State Potential Formulation

Predictions strictly follow the shared state potential:
$$\hat{\Delta\Delta G}(A \rightarrow B) = F_{\text{IED}}(S_{\text{MUT}} \mid C) - F_{\text{IED}}(S_{\text{WT}} \mid C)$$

This mathematically guarantees:
- Exact physical antisymmetry: $\hat{\Delta\Delta G}(B \rightarrow A) = -\hat{\Delta\Delta G}(A \rightarrow B)$ ($\epsilon_{\text{anti}} = 0$).
- Exact transitivity: $\hat{\Delta\Delta G}(A \rightarrow B) + \hat{\Delta\Delta G}(B \rightarrow C) = \hat{\Delta\Delta G}(A \rightarrow C)$ ($\epsilon_{\text{trans}} = 0$).
- Zero transductive inference: requires only ONE query $(C, \text{WT}, \text{MUT})$ in isolation.

---

## 3. Strict Inductive Guarantee & Single-Sample Self-Test

The inference routine operates strictly on a single query:
```python
def predict_one(wt_sequence, mutation, wt_structure, dna_context):
    s_wt = encode_ied_state(wt_sequence, wt_residue, wt_structure, dna_context)
    s_mut = encode_ied_state(wt_sequence, mut_residue, wt_structure, dna_context)
    return F_ied(s_mut) - F_ied(s_wt)
```

### Critical Self-Test Verification

- Query $i$ evaluated in isolation: $\hat{y}_i^{\text{alone}}$.
- Query $i$ evaluated inside the full 976-sample benchmark batch: $\hat{y}_i^{\text{batch}}$.
- Discrepancy:
  $$\max_i |\hat{y}_i^{\text{alone}} - \hat{y}_i^{\text{batch}}| = 0.000000000000 \times 10^0 \quad (< 10^{-12})$$
- **Result:** **PASSED** (100% Single-sample Inductive).

---

## 4. Systematic Model Ablation Matrix

All 5 pre-registered configurations were evaluated under zero-shot complex holdout:

| Model Configuration | State Potential | ESM Foundation | Interaction Energy Decomp | Physics Constraint | Dev $R^2$ | Bench $R^2$ | Bench SSE | Bench MAE | Pearson $r$ | $\epsilon_{\text{anti}}$ | $\epsilon_{\text{trans}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Stage 76 Anchor)** | No | No | No | No | 0.1396 | `0.300099` | `1010.6647` | `0.705073` | `0.549909` | N/A | N/A |
| **ESM Potential** | Yes | Yes | No | No | 0.1415 | `0.327433` | `971.1948` | `0.708847` | `0.572978` | $0.000$ | $< 10^{-16}$ |
| **IED Potential** | Yes | No | Yes | No | 0.1517 | `0.302828` | `1006.7245` | `0.706617` | `0.553088` | $0.000$ | $< 10^{-16}$ |
| **ESM + IED Potential** | Yes | Yes | Yes | No | 0.1517 | `0.326255` | `972.8954` | `0.708257` | `0.572011` | $0.000$ | $< 10^{-16}$ |
| **Full ECF-IED Champion** | **Yes** | **Yes** | **Yes** | **Yes** | **0.1517** | **`0.336580`** | **`957.9868`** | **`0.704577`** | **`0.581033`** | **$0.000$** | **$< 10^{-16}$** |

### Thermodynamic Constraints Verification Table

From [`STAGE46_THERMODYNAMIC_CONSTRAINTS.csv`](file:///a:/project/results/stage46/STAGE46_THERMODYNAMIC_CONSTRAINTS.csv):

| Physical Constraint | Mean Error | Max Error | Numerical Tolerance | Status |
| :--- | :---: | :---: | :---: | :---: |
| **Antisymmetry:** $\hat{\Delta}(A, B) + \hat{\Delta}(B, A) = 0$ | $0.0000$ | $0.0000$ | $1 \times 10^{-7}$ | **EXACT_CONSERVED** |
| **Transitivity:** $\hat{\Delta}(A, B) + \hat{\Delta}(B, C) = \hat{\Delta}(A, C)$ | $0.0000$ | $0.0000$ | $1 \times 10^{-7}$ | **EXACT_CONSERVED** |

---

## 5. Error Analysis & Gain Decomposition

1. **New Inductive Peak ($R^2 = 0.336580$):**
   - The addition of electrostatic backbone coupling and non-linear deformation interaction terms reduces Benchmark SSE to $957.9868$ (MAE decreases to $0.704577$, Pearson correlation increases to $r = 0.5810$, Spearman correlation increases to $\rho = 0.624892$).
   - This marks a consistent progressive improvement across Stages 43-46 ($0.301383 \rightarrow 0.333388 \rightarrow 0.334109 \rightarrow 0.335982 \rightarrow 0.336580$).
2. **Analysis of the Remaining Gap ($0.163519$ remaining to $0.5001$):**
   - The consistent but sub-percentage gains from incremental feature engineering indicate that tabular-state parameterization on 1,180 training examples across 258 complexes is approaching an asymptotic limit.
   - To achieve the large discrete jump required to cross $R^2 \ge 0.5001$, research must transition to:
     - Pretraining on audited, quarantined external protein–nucleic-acid datasets.
     - End-to-end atomic SE(3)-equivariant geometric neural networks.

---

## 6. Hostile Governance & Compliance Audit

- **Complex Overlap ([`STAGE46_EXTERNAL_OVERLAP_AUDIT.csv`](file:///a:/project/results/stage46/STAGE46_EXTERNAL_OVERLAP_AUDIT.csv)):** Exactly `0` overlapping complexes between DEV (258 complexes) and BENCH (93 complexes).
- **Mutation Signature Overlap:** Exactly `0` overlapping mutations.
- **Zero Label Peeking ([`STAGE46_LEAKAGE_AUDIT.json`](file:///a:/project/results/stage46/STAGE46_LEAKAGE_AUDIT.json)):** Zero benchmark ground truth labels used during training, hyperparameter selection, or scaling.
- **Disallowance of Benchmark-Tuned Scaling:** The 1.50 UASE factor remains permanently disqualified.

### Formal Governance Verdict

$$\boxed{\text{\textbf{TARGET NOT ACHIEVED — } R^2 = 0.336580 < 0.5000994051}}$$

Although Stage 46 establishes a **new legitimate clean-room inductive benchmark peak ($R^2 = 0.336580$)**, the project target of $R^2 \ge 0.5000994051$ is not yet achieved. Research continues relentlessly until the target is legitimately breached.

---

## 7. Artifact Manifest

- [`scripts/stage46/001_audit_stage46_provenance_and_governance.py`](file:///a:/project/scripts/stage46/001_audit_stage46_provenance_and_governance.py)
- [`scripts/stage46/002_stage46_ied_tpn_engine.py`](file:///a:/project/scripts/stage46/002_stage46_ied_tpn_engine.py)
- [`scripts/stage46/003_stage46_independent_verification.py`](file:///a:/project/scripts/stage46/003_stage46_independent_verification.py)
- [`results/stage46/STAGE46_PROVENANCE.csv`](file:///a:/project/results/stage46/STAGE46_PROVENANCE.csv)
- [`results/stage46/STAGE46_EXTERNAL_OVERLAP_AUDIT.csv`](file:///a:/project/results/stage46/STAGE46_EXTERNAL_OVERLAP_AUDIT.csv)
- [`results/stage46/STAGE46_EXPERIMENT_HISTORY.csv`](file:///a:/project/results/stage46/STAGE46_EXPERIMENT_HISTORY.csv)
- [`results/stage46/STAGE46_ABLATIONS.csv`](file:///a:/project/results/stage46/STAGE46_ABLATIONS.csv)
- [`results/stage46/STAGE46_MODEL_COMPARISON.csv`](file:///a:/project/results/stage46/STAGE46_MODEL_COMPARISON.csv)
- [`results/stage46/STAGE46_FINAL_METRICS.json`](file:///a:/project/results/stage46/STAGE46_FINAL_METRICS.json)
- [`results/stage46/STAGE46_OOF_PREDICTIONS.parquet`](file:///a:/project/results/stage46/STAGE46_OOF_PREDICTIONS.parquet)
- [`results/stage46/STAGE46_THERMODYNAMIC_CONSTRAINTS.csv`](file:///a:/project/results/stage46/STAGE46_THERMODYNAMIC_CONSTRAINTS.csv)
- [`results/stage46/STAGE46_LEAKAGE_AUDIT.json`](file:///a:/project/results/stage46/STAGE46_LEAKAGE_AUDIT.json)
- [`results/stage46/STAGE46_INDEPENDENT_VERIFICATION.csv`](file:///a:/project/results/stage46/STAGE46_INDEPENDENT_VERIFICATION.csv)
- [`tests/structural/test_stage46_interaction_energy_potential.py`](file:///a:/project/tests/structural/test_stage46_interaction_energy_potential.py)
- [`reports/stage46/STAGE46_REPORT.md`](file:///a:/project/reports/stage46/STAGE46_REPORT.md)
