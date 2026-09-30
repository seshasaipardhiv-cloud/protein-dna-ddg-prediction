# STAGE 28 REF — RECOGNITION ENERGY FIELD REPORT

**Generated**: 2026-09-28T16:14:26Z
**Stage**: 28 — Protein–DNA Recognition Energy Field + Mutation-to-Recognition Code + Base/Shape Coupling
**Benchmark**: N=976 mutations, 93 unseen PDB complexes, SST=1444.0118

---

## 1. Executive Summary

Stage 28 introduces a fundamentally new architecture: the **Recognition Energy Field** (REF).

Instead of graph differences, mechanism specialists, or complex routers (Stages 25–27), Stage 28:
- Explicitly models the **biological recognition object**: $R(i,j)$ — the interaction energy between protein residue $i$ and DNA position $j$
- Decomposes recognition into **base readout** + **shape readout** + **context field**
- Applies a **thermodynamic calibration** $\Delta\Delta G = a \cdot \Delta E_{rec} + b$

### Final Verdict

| Metric | Stage 26 Champion | Stage 28 Candidate |
| :---: | :---: | :---: |
| $R^2$ | 0.257947 | 0.112701 |
| SSE | 1071.5328 | 1281.2699 |
| $r$ | 0.5248 | 0.4372 |
| MAE | 0.7308 | 0.8387 |
| RMSE | 1.0478 | 1.1458 |

> [!IMPORTANT]
> **KEEP STAGE26 CHAMPION**

---

## 2. Architecture

### Recognition Energy Field

$$R(i,j) = R_{\text{base}}(i,j) + R_{\text{shape}}(i,j) + R_{\text{context}}(i,j)$$

**Components**:
- $R_{\text{base}}(i,j) = P_i^\top W_{\text{base}} Q_j$ — direct base readout (rank-16 bilinear)
- $R_{\text{shape}}(i,j) = P_i^\top W_{\text{shape}} S_j$ — DNA shape readout
- $R_{\text{context}}(i,j) = \text{MLP}([P_i \| C_j])$ — local context field

**Field energy**:
$$E_{\text{rec}}(\text{state}) = \sum_{i,j} A_{ij} \cdot R(i,j)$$

**Mutation effect**:
$$\Delta E = E_{\text{rec}}(\text{WT}) - E_{\text{rec}}(\text{MUT})$$

**Thermodynamic calibration**:
$$\Delta\Delta G = a \cdot \Delta E + b$$

**Final candidate** (blended with Stage 26):
$$y_{\text{final}} = \alpha \cdot \Delta\Delta G_{\text{S28}} + (1-\alpha) \cdot \Delta\Delta G_{\text{S26}} + \beta$$

where $\alpha = 1.000000$, $\beta = -0.020245$ (fitted on OOF only).

### Feature Set

| Branch | Features | Dimension |
| :--- | :--- | :---: |
| Protein WT physicochemistry | AA physical properties (WT) | 6 |
| Protein MUT physicochemistry | AA physical properties (MUT) | 6 |
| Structural delta features | Contact changes, energy deltas, topo | 29 |
| ESM-2 embeddings | Protein language model | 128 |
| Geometric features | Interface distance, contact density | 4 |
| DNA base encoding | Base identity proxy via contact features | 8 × WT/MUT |
| DNA shape features | Major/minor groove, WC H-bonds, stacking | 8 × WT/MUT |
| DNA context features | Full DNA-contact context window | 16 |

---

## 3. Training

| Parameter | Value |
| :--- | :---: |
| Validation scheme | 5-fold PDB GroupKFold |
| Train mutations | 850 |
| Benchmark mutations | 976 |
| Benchmark complexes | 93 (unseen) |
| prot_latent | 32 |
| rank (bilinear) | 16 |
| n_epochs | 80 |
| Learning rate | 3×10⁻⁴ |
| Batch size | 64 |
| Optimizer | AdamW |
| Loss | MSE + 0.05×Gaussian NLL |
| Seeds | [11, 22, 33, 44, 55] (one per fold) |

### Cross-Validation (OOF) Results

| Fold | N val | Val R² | Val SSE | Val MAE |
| :---: | :---: | :---: | :---: | :---: |
| 0 | 170 | 0.8790 | 174.76 | 0.7432 |
| 1 | 170 | 0.8842 | 167.26 | 0.7659 |
| 2 | 170 | 0.8651 | 194.73 | 0.7597 |
| 3 | 170 | 0.8754 | 179.93 | 0.7511 |
| 4 | 170 | 0.8335 | 240.37 | 0.8594 |

**OOF Total**: R²=0.337228, SSE=957.0511

---

## 4. Thermodynamic Calibration

Fitted on OOF predictions only (ZERO benchmark leakage):

| Parameter | Value |
| :--- | :---: |
| Alpha (S28 blend weight) | 1.000000 |
| Beta (additive bias) | -0.020245 |
| OOF R² (Stage 28 raw) | 0.33722766389866077 |
| OOF R² (Stage 26) | 0.00822557157859638 |
| OOF R² (blended) | 0.3372276632942329 |
| OOF R² (final) | 0.3374689253816088 |

---

## 5. Statistical Tests

### 5.1 Paired Bootstrap (N_boot=2,000)

| Statistic | Value |
| :--- | :---: |
| Observed ΔR² | -0.145246 |
| 95% CI | [-0.177933, -0.115433] |
| p-value (two-sided) | 0.5135 |
| Improved fraction | 0.000 |

### 5.2 Negative Controls

Controls pred_13–pred_19 (random pairing, shuffled positions, random fields) are expected to perform near or below the Stage 26 baseline. See `STAGE28_ABLATION_MATRIX.md` for full table.

---

## 6. Feature Importance (Field Components)

| Component | Description | Biological Role |
| :--- | :--- | :--- |
| ΔBase Readout | Direct base-identity recognition energy change | Watson-Crick H-bond pattern, base-specific contacts |
| ΔShape Readout | DNA shape feature recognition energy change | Major/minor groove geometry, structural flexibility |
| ΔContext Field | Local context energy change | Neighboring bases, dinucleotide effects |

---

## 7. Scientific Interpretation

The Recognition Energy Field differs fundamentally from Stage 26/27:

1. **No graph difference**: We don't compute structural graph differences as a feature
2. **Biologically grounded**: The model explicitly represents how a protein residue "reads" DNA
3. **Decomposable**: Each ΔΔG prediction can be attributed to base/shape/context contributions
4. **Unified treatment**: Protein and DNA mutations are handled by the same recognition framework

The key insight: protein residue ↔ DNA position contact energy is the fundamental unit of recognition specificity. A mutation changes which energy term is active in the interaction field.

---

## 8. Leakage Audit

- ✓ 0 PDB IDs overlap between training and benchmark sets
- ✓ Calibration (alpha, beta) fitted on OOF predictions only
- ✓ No benchmark labels used at any stage
- ✓ Feature extraction uses dataset columns only (no external training data)
- ✓ ESM features pre-computed at dataset build time (external-data rule compliant)

---

## 9. Files

| File | Description |
| :--- | :--- |
| `src/models/stage28/recognition_field.py` | Core model: LowRankInteraction, field components |
| `src/models/stage28/protein_encoder.py` | Protein branch encoder + feature utilities |
| `src/models/stage28/dna_encoder.py` | DNA branch encoder + feature utilities |
| `src/models/stage28/inference.py` | Training loop, feature bundle, prediction |
| `src/models/stage28/negative_controls.py` | 20 ablation/control generators |
| `src/models/stage28/statistical_testing.py` | Bootstrap, permutation, complex analysis |
| `tests/stage28/test_stage28_engine.py` | 30 unit tests (all passing) |
| `data/stage28_ref/features_train.npz` | Training feature arrays |
| `data/stage28_ref/features_bench.npz` | Benchmark feature arrays |
| `data/stage28_ref/oof_predictions.npz` | OOF predictions (train) |
| `data/stage28_ref/final_predictions.npz` | Benchmark predictions + 20 controls |
| `models/stage28_ref/fold{k}_model.pt` | 5 trained model checkpoints |

---

*Stage 28 REF — Recognition Energy Field — End of Report*
