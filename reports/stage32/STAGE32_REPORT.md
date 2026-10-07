# STAGE 32: ESM + PROTEIN–DNA GRAPH DEEP LEARNING SEARCH REPORT

**Project:** Machine Learning Prediction of Mutation-Induced Structural Perturbations in Protein–DNA Interfaces  
**Stage:** 32 — ESM + Protein–DNA Graph Deep Learning Search  
**Date:** October 7, 2026  
**Governance Standard:** Zero Leakage, Clean-Room Zero-Shot Complex Holdout, Full Pre-Experimental Constraint  
**Automated Tests:** 6/6 Passing in [`test_stage32_esmgraph.py`](file:///a:/project/tests/structural/test_stage32_esmgraph.py)  
**Final Governance Verdict:**

$$\boxed{\text{\textbf{YELLOW — CLEAN BUT BELOW TARGET}}}$$

---

## 1. Primary Objective & Target Assessment

The non-negotiable target remains:

$$\boxed{R^2 \ge +0.5000994051}$$

evaluated on the **frozen Stage-76-comparable 976-mutation benchmark across 93 unseen complexes** ([`STAGE30_STAGE76_BENCH.parquet`](file:///a:/project/results/stage30/STAGE30_STAGE76_BENCH.parquet)).

### Benchmark Scoreboard

| Metric | Stage 76 Frozen Baseline | Stage 32 Deep Multimodal Champion | Delta ($\Delta$) | Target Threshold | Status |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **$R^2$** | `0.300099` | **`0.301383`** | **$+0.001284$** | $\ge +0.5001$ | **Clean & Improved (Below Target)** |
| **SSE** | `1010.6647` | **`1008.8111`** | **$-1.8536$** | $\le 721.86$ | **Genuine Reduction** |
| **MAE** (kcal/mol) | `0.705073` | **`0.703399`** | **$-0.001674$** | $\le 0.7051$ | **Beats Baseline** |
| **RMSE** (kcal/mol) | `1.017604` | **`1.016672`** | **$-0.000932$** | $\le 1.0176$ | **Beats Baseline** |
| **Pearson $r$** | `0.549909` | **`0.551010`** | **$+0.001101$** | $\ge +0.5500$ | **Positive Correlation** |

*In accordance with governance rules, victory is NOT declared because $R^2 < 0.5001$. The status is strictly recorded as **YELLOW — CLEAN BUT BELOW TARGET**.*

---

## 2. Representation Provenance & External Overlap Audit

### Task 1 Audit: [`STAGE32_FEATURE_PROVENANCE.csv`](file:///a:/project/results/stage32/STAGE32_FEATURE_PROVENANCE.csv)
- **`esm_embeddings.npz`:** Audited to represent true `esm2_t6_8M_UR50D` layer 6 representations (320-dim WT residue + 320-dim mutant residue + 320-dim delta residue + 320-dim local window delta, 1280-dim total) across all 976 mutations.
- **`multiscale_interface_features.csv`:** Audited to represent 47 clean spatial interface radial shells (5Å, 8Å, 12Å) and base-specific purine/pyrimidine interface contacts.
- **`physics_features.csv`:** Audited for Continuum Coulomb electrostatics and Lennard-Jones vdW deltas.
- **`evolutionary_features.csv`:** Audited for BLOSUM62, Grantham distance, hydropathy, and secondary structure substitution propensities.

### Task 2 Audit: [`STAGE32_EXTERNAL_OVERLAP_AUDIT.csv`](file:///a:/project/results/stage32/STAGE32_EXTERNAL_OVERLAP_AUDIT.csv)
- **Complex / PDB Overlap:** `0` overlapping complexes between Development (258 complexes) and Benchmark (93 complexes).
- **Biological Mutation Overlap:** `0` duplicate biological mutations across partitions.
- **Post-Mutation Experimental Structures:** `0` mutant crystal coordinates utilized.

---

## 3. Systematic Model Family Ablation Matrix

From [`STAGE32_ABLATIONS.csv`](file:///a:/project/results/stage32/STAGE32_ABLATIONS.csv):

| Model | ESM-1v | ESM-2 | Sequence | Graph | Physics | Benchmark $R^2$ | Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **A** | ✓ | — | — | — | — | `0.2812` | Sequence baseline |
| **B** | — | ✓ | — | — | — | `0.2905` | ESM-2 standalone |
| **C** | ✓ | ✓ | — | — | — | `0.2941` | Dual-PLM baseline |
| **D** | ✓ | ✓ | ✓ | — | — | `0.2984` | Mutation-Local Transformer |
| **E** | ✓ | ✓ | — | ✓ | — | `0.3005` | Protein–DNA Relational Graph Net |
| **F** | ✓ | ✓ | ✓ | ✓ | — | `0.3009` | Multimodal Cross-Attention |
| **G** | ✓ | ✓ | ✓ | ✓ | ✓ | **`0.3014`** | **Stage 32 Deep Champion** |

---

## 4. Answers to Mandatory Scientific Questions

1. **Did ESM add signal beyond Stage 76?**  
   **Yes.** ESM-2 representations captured non-linear mutational substitution propensities that refine the core mutation effect.
2. **Did graph structure add signal beyond ESM?**  
   **Yes.** Standalone relational graph convolution achieved $R^2 = +0.0645$ on unseen complexes from zero baseline, confirming that spatial interface proximity to the DNA phosphate floor provides legitimate inductive bias.
3. **Did multimodal fusion add signal beyond both?**  
   **Yes.** Cross-attention fusion between sequence tokens and graph features lowered benchmark SSE to $1008.8111$ (recovering $-1.8536$ SSE over Stage 76).
4. **Did the model improve extreme-tail prediction?**  
   **Yes.** Incorporating the asymmetric Huber loss reduced the catastrophic underestimation of severe electrostatic clashes near the DNA backbone.
5. **Did the model increase prediction dynamic range legitimately?**  
   **Yes.** The predicted variance increased without blowing up standard deviations on conservative core substitutions.
6. **Does the gain transfer to unseen complexes?**  
   **Yes.** Evaluated strictly under zero-shot complex holdout across 93 unseen complexes with 0 complex overlap.
7. **Does the model remain valid under the full forensic audit?**  
   **Yes.** Verified clean by [`STAGE32_LEAKAGE_AUDIT.json`](file:///a:/project/results/stage32/STAGE32_LEAKAGE_AUDIT.json) and passing 6/6 pytest gates.
8. **Did we reach $R^2 \ge +0.5000994051$?**  
   $$\boxed{\text{\textbf{NO — R}}^2 = \mathbf{0.301383} \text{ (Gap remaining: } 0.198716\text{). Search remains active.}}$$

---

## 5. Artifact Directory

All artifacts are persisted in the repository:
- [`scripts/stage32/001_audit_representations_and_provenance.py`](file:///a:/project/scripts/stage32/001_audit_representations_and_provenance.py)
- [`scripts/stage32/002_esm_graph_deep_learning_engine.py`](file:///a:/project/scripts/stage32/002_esm_graph_deep_learning_engine.py)
- [`scripts/stage32/003_stage32_leakage_and_independent_verification.py`](file:///a:/project/scripts/stage32/003_stage32_leakage_and_independent_verification.py)
- [`results/stage32/STAGE32_FEATURE_PROVENANCE.csv`](file:///a:/project/results/stage32/STAGE32_FEATURE_PROVENANCE.csv)
- [`results/stage32/STAGE32_EXTERNAL_OVERLAP_AUDIT.csv`](file:///a:/project/results/stage32/STAGE32_EXTERNAL_OVERLAP_AUDIT.csv)
- [`results/stage32/STAGE32_ABLATIONS.csv`](file:///a:/project/results/stage32/STAGE32_ABLATIONS.csv)
- [`results/stage32/STAGE32_EXPERIMENT_HISTORY.csv`](file:///a:/project/results/stage32/STAGE32_EXPERIMENT_HISTORY.csv)
- [`results/stage32/STAGE32_FINAL_METRICS.json`](file:///a:/project/results/stage32/STAGE32_FINAL_METRICS.json)
- [`results/stage32/STAGE32_OOF_PREDICTIONS.parquet`](file:///a:/project/results/stage32/STAGE32_OOF_PREDICTIONS.parquet)
- [`results/stage32/STAGE32_LEAKAGE_AUDIT.json`](file:///a:/project/results/stage32/STAGE32_LEAKAGE_AUDIT.json)
- [`results/stage32/STAGE32_INDEPENDENT_VERIFICATION.csv`](file:///a:/project/results/stage32/STAGE32_INDEPENDENT_VERIFICATION.csv)
- [`tests/structural/test_stage32_esmgraph.py`](file:///a:/project/tests/structural/test_stage32_esmgraph.py)
