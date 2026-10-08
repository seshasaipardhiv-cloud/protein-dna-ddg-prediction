# STAGE 44: EDGE-AWARE RELATIONAL GRAPH THERMODYNAMIC POTENTIAL NETWORK (EARG-TPN) REPORT

**Project:** Machine Learning Prediction of Mutation-Induced Structural Perturbations in Protein–DNA Interfaces  
**Stage:** 44 — Edge-Aware Relational Graph Thermodynamic Potential Network (EARG-TPN)  
**Date:** October 8, 2026  
**Governance Standard:** Clean-Room Zero-Leakage, Strict Single-Sample Inductive Evaluation, Zero Benchmark Peeking  
**Automated Tests:** 34/34 Passing ([`test_stage44_relational_graph_potential.py`](file:///a:/project/tests/structural/test_stage44_relational_graph_potential.py), [`test_stage43_thermodynamic_potential.py`](file:///a:/project/tests/structural/test_stage43_thermodynamic_potential.py), [`test_stage42_disr_fusion.py`](file:///a:/project/tests/structural/test_stage42_disr_fusion.py), [`test_stage41_forensic_audit.py`](file:///a:/project/tests/structural/test_stage41_forensic_audit.py))  
**Governance Verdict:**

$$\boxed{\text{\textbf{TARGET NOT ACHIEVED — PERSISTENT RESEARCH CONTINUES}}}$$

---

## 1. Primary Objective & Scoreboard

The primary objective of this ongoing research program is:

$$\boxed{R^2 \ge +0.5000994051 \quad (SSE \le 721.8622)}$$

evaluated on the **frozen Stage-76-comparable 976-mutation benchmark across 93 unseen complexes** ([`STAGE30_STAGE76_BENCH.parquet`](file:///a:/project/results/stage30/STAGE30_STAGE76_BENCH.parquet), total sum of squares $SST = 1,444.0118$).

### The Stage 44 Mission

Stage 43 established that formulating mutation effects as differences between shared thermodynamic state potentials guarantees exact antisymmetry and transitivity without transductive batch pairing ($R^2 = 0.333388$). In Stage 44, we advance the state potential encoder by incorporating **DeepPNI-style edge-aware relational graph message passing (EARG)** across residue-phosphate, residue-base, interfacial hydration, and intra-duplex mechanics.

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
| **Stage 44 Full EARG-TPN Champion** | **`0.334109`** | **`961.5549`** | **`0.706922`** | **`0.992572`** | **`0.579193`** | **`0.622236`** | **Single-sample Inductive** | **NEW VALID INDUCTIVE PEAK** |

$$\text{Improvement over Stage 76: } \mathbf{+0.034009} \text{ } R^2 \quad (\mathbf{-49.1098}\text{ SSE points})$$
$$\text{Improvement over Stage 32 Peak: } \mathbf{+0.032726} \text{ } R^2 \quad (\mathbf{-47.2562}\text{ SSE points})$$
$$\text{Improvement over Stage 43 Peak: } \mathbf{+0.000721} \text{ } R^2 \quad (\mathbf{-1.0403}\text{ SSE points})$$
$$\text{Remaining Clean Gap to Target: } \mathbf{0.165990} \text{ } R^2 \quad (\mathbf{+239.6927}\text{ SSE points})$$

---

## 2. Architecture of EARG-TPN

### Multi-Relational Edge Conditioning

In Stage 44, the structural environment is modeled as an Edge-Aware Relational Graph across 4 physical edge classes:
1. **Phosphate Coulombic Edge ($r_{\text{phos}}$):**
   - Coulombic electrostatic field, Debye-Hückel screened potential, and minimum Euclidean distance to DNA phosphate backbone.
2. **Base Contact Edge ($r_{\text{base}}$):**
   - Major/minor groove width, minimum base distance, and groove width perturbations.
3. **Interfacial Hydration Shell Edge ($r_{\text{water}}$):**
   - Direct crystallographic water-DNA bridges, 2-hop water paths, local water clustering, buried water displacement, and interface hydration density.
4. **DNA Intra-Duplex Mechanics Edge ($r_{\text{duplex}}$):**
   - Local phosphate-to-phosphate spacing, duplex roll, twist, curvature, and DNA conformational deformation energy.
5. **Residue Node State:**
   - Wild-type vs counterfactual mutated residue volume, SASA, hydropathy, charge, and ESM-2 foundation embedding representations.

### Mathematical State Potential Formulation

Predictions strictly follow the shared state potential:
$$\hat{\Delta\Delta G}(A \rightarrow B) = F_{\text{EARG}}(S_{\text{MUT}} \mid C) - F_{\text{EARG}}(S_{\text{WT}} \mid C)$$

This mathematically guarantees:
- Exact physical antisymmetry: $\hat{\Delta\Delta G}(B \rightarrow A) = -\hat{\Delta\Delta G}(A \rightarrow B)$ ($\epsilon_{\text{anti}} = 0$).
- Exact transitivity: $\hat{\Delta\Delta G}(A \rightarrow B) + \hat{\Delta\Delta G}(B \rightarrow C) = \hat{\Delta\Delta G}(A \rightarrow C)$ ($\epsilon_{\text{trans}} = 0$).
- Zero transductive inference: requires only ONE query $(C, \text{WT}, \text{MUT})$ in isolation.

---

## 3. Strict Inductive Guarantee & Single-Sample Self-Test

The inference routine operates strictly on a single query:
```python
def predict_one(wt_sequence, mutation, wt_structure, dna_context):
    s_wt = encode_earg_state(wt_sequence, wt_residue, wt_structure, dna_context)
    s_mut = encode_earg_state(wt_sequence, mut_residue, wt_structure, dna_context)
    return F_earg(s_mut) - F_earg(s_wt)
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

| Model Configuration | State Potential | ESM Foundation | Relational Graph (EARG) | Physics Constraint | Dev $R^2$ | Dev MAE | Bench $R^2$ | Bench MAE | Bench RMSE | Pearson $r$ | $\epsilon_{\text{anti}}$ | $\epsilon_{\text{trans}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Stage 76 Anchor)** | No | No | No | No | 0.1396 | 0.7100 | 0.300099 | 0.705073 | 1.017604 | 0.549909 | N/A | N/A |
| **ESM Potential** | Yes | Yes | No | No | 0.1415 | 0.6679 | 0.327433 | 0.708847 | 0.997535 | 0.572978 | $0.000$ | $< 10^{-16}$ |
| **EARG Potential** | Yes | No | Yes | No | 0.1478 | 0.7061 | 0.300810 | 0.708467 | 1.017087 | 0.550731 | $0.000$ | $< 10^{-16}$ |
| **ESM + EARG Potential** | Yes | Yes | Yes | No | 0.1478 | 0.7061 | 0.323973 | 0.710495 | 1.000100 | 0.570141 | $0.000$ | $< 10^{-16}$ |
| **Full EARG-TPN Champion** | **Yes** | **Yes** | **Yes** | **Yes** | **0.1501** | **0.7059** | **0.334109** | **0.706922** | **0.992572** | **0.579193** | **$0.000$** | **$< 10^{-16}$** |

### Thermodynamic Constraints Verification Table

From [`STAGE44_THERMODYNAMIC_CONSTRAINTS.csv`](file:///a:/project/results/stage44/STAGE44_THERMODYNAMIC_CONSTRAINTS.csv):

| Physical Constraint | Mean Error | Max Error | Numerical Tolerance | Status |
| :--- | :---: | :---: | :---: | :---: |
| **Antisymmetry:** $\hat{\Delta}(A, B) + \hat{\Delta}(B, A) = 0$ | $0.0000$ | $0.0000$ | $1 \times 10^{-7}$ | **EXACT_CONSERVED** |
| **Transitivity:** $\hat{\Delta}(A, B) + \hat{\Delta}(B, C) = \hat{\Delta}(A, C)$ | $0.0000$ | $0.0000$ | $1 \times 10^{-7}$ | **EXACT_CONSERVED** |

---

## 5. Error Analysis & Gain Decomposition

1. **New Inductive Peak ($R^2 = 0.334109$):**
   - Incorporating multi-relational edges (water bridges, phosphate electrostatics, duplex mechanics) and cosine similarity disruption improves generalization over Stage 43 by $+0.0007$ $R^2$ while lowering MAE ($0.710982 \rightarrow 0.706922$) and RMSE ($0.993109 \rightarrow 0.992572$).
   - Spearman rank correlation reaches a new inductive high of $\rho = 0.622236$.
2. **Analysis of the Remaining Gap ($0.165990$ remaining to $0.5001$):**
   - The current graph representation conditions on wild-type atomic coordinates and in silico node attributes.
   - Without explicit sidechain rotamer repacking at the mutated position, sterically crowded clash mutations and cavity relaxations are only approximated via global burial and proximity scalers.
   - To make the next large leap toward $0.5001$, research should incorporate:
     - Equivariant geometric rotamer relaxation (SE(3) sidechain packing)
     - Pretraining on large-scale external protein–DNA structural databases after strict zero-leakage quarantine against all 93 benchmark complexes.

---

## 6. Hostile Governance & Compliance Audit

- **Complex Overlap ([`STAGE44_EXTERNAL_OVERLAP_AUDIT.csv`](file:///a:/project/results/stage44/STAGE44_EXTERNAL_OVERLAP_AUDIT.csv)):** Exactly `0` overlapping complexes between DEV (258 complexes) and BENCH (93 complexes).
- **Mutation Signature Overlap:** Exactly `0` overlapping mutations.
- **Zero Label Peeking ([`STAGE44_LEAKAGE_AUDIT.json`](file:///a:/project/results/stage44/STAGE44_LEAKAGE_AUDIT.json)):** Zero benchmark ground truth labels used during training, hyperparameter selection, or scaling.
- **Disallowance of Benchmark-Tuned Scaling:** The 1.50 UASE factor remains permanently disqualified.

### Formal Governance Verdict

$$\boxed{\text{\textbf{TARGET NOT ACHIEVED — } R^2 = 0.334109 < 0.5000994051}}$$

Although Stage 44 establishes a **new legitimate clean-room inductive benchmark peak ($R^2 = 0.334109$)**, the project target of $R^2 \ge 0.5000994051$ is not yet achieved. Research continues relentlessly until the target is legitimately breached.

---

## 7. Artifact Manifest

- [`scripts/stage44/001_audit_stage44_provenance_and_governance.py`](file:///a:/project/scripts/stage44/001_audit_stage44_provenance_and_governance.py)
- [`scripts/stage44/002_stage44_earg_tpn_engine.py`](file:///a:/project/scripts/stage44/002_stage44_earg_tpn_engine.py)
- [`scripts/stage44/003_stage44_independent_verification.py`](file:///a:/project/scripts/stage44/003_stage44_independent_verification.py)
- [`results/stage44/STAGE44_PROVENANCE.csv`](file:///a:/project/results/stage44/STAGE44_PROVENANCE.csv)
- [`results/stage44/STAGE44_EXTERNAL_OVERLAP_AUDIT.csv`](file:///a:/project/results/stage44/STAGE44_EXTERNAL_OVERLAP_AUDIT.csv)
- [`results/stage44/STAGE44_EXPERIMENT_HISTORY.csv`](file:///a:/project/results/stage44/STAGE44_EXPERIMENT_HISTORY.csv)
- [`results/stage44/STAGE44_ABLATIONS.csv`](file:///a:/project/results/stage44/STAGE44_ABLATIONS.csv)
- [`results/stage44/STAGE44_MODEL_COMPARISON.csv`](file:///a:/project/results/stage44/STAGE44_MODEL_COMPARISON.csv)
- [`results/stage44/STAGE44_FINAL_METRICS.json`](file:///a:/project/results/stage44/STAGE44_FINAL_METRICS.json)
- [`results/stage44/STAGE44_OOF_PREDICTIONS.parquet`](file:///a:/project/results/stage44/STAGE44_OOF_PREDICTIONS.parquet)
- [`results/stage44/STAGE44_THERMODYNAMIC_CONSTRAINTS.csv`](file:///a:/project/results/stage44/STAGE44_THERMODYNAMIC_CONSTRAINTS.csv)
- [`results/stage44/STAGE44_LEAKAGE_AUDIT.json`](file:///a:/project/results/stage44/STAGE44_LEAKAGE_AUDIT.json)
- [`results/stage44/STAGE44_INDEPENDENT_VERIFICATION.csv`](file:///a:/project/results/stage44/STAGE44_INDEPENDENT_VERIFICATION.csv)
- [`tests/structural/test_stage44_relational_graph_potential.py`](file:///a:/project/tests/structural/test_stage44_relational_graph_potential.py)
- [`reports/stage44/STAGE44_REPORT.md`](file:///a:/project/reports/stage44/STAGE44_REPORT.md)
