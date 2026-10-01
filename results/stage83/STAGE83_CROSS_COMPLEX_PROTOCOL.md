# STAGE 83 — HARD CROSS-COMPLEX VALIDATION PROTOCOL

## Executive Summary
Stage 82 revealed that aggressive development optimization on a single locked cohort can produce massive apparent gains (-65.62 SSE) that completely fail to generalize to unseen benchmark complexes (+4.1082 SSE).
Stage 83 establishes a **5-split cross-complex protocol** spanning all 2,146 non-benchmark mutations across 408 complexes, ensuring that no model advances unless its performance improves across multiple independent holdout dimensions.

---

## The 5 Independent Protocol Splits

| Split ID | Evaluation Dimension | Grouping Criterion | Folds | Purpose |
| :--- | :--- | :--- | :---: | :--- |
| **Split A** | Random Complex Holdout | `GroupKFold(n_splits=5)` by `complex_id` | 5 | Unbiased cross-complex transfer |
| **Split B** | Structural-Family Holdout | Grouping by interface archetype / fold class | 5 | Invariance across structural families |
| **Split C** | Interface-Archetype Holdout | Balanced clustering of interface contact types | 5 | Invariance across physical contact geometry |
| **Split D** | DNA-Context Holdout | 5 tiers of DNA deformation / conformational response | 5 | Robustness across DNA rigidity/deformability |
| **Split E** | Novelty Holdout | Top 20% most novel complexes in Fold 0 | 5 | Stress-test under high structural novelty |

---

## Stage 76 Baseline Performance Across Splits

| Protocol Split | Total SSE | Mean Fold SSE | Mean Fold MAE | Mean Fold RMSE |
| :--- | :---: | :---: | :---: | :---: |
| **Split A (Random Complex)** | 3477.85 | 695.57 ± 158.45 | 0.9192 | 1.2654 |
| **Split B (Structural-Family)** | 3477.85 | 695.57 ± 928.91 | 0.8550 | 1.0650 |
| **Split C (Interface-Archetype)** | 3477.85 | 695.57 ± 25.11 | 0.9270 | 1.2837 |
| **Split D (DNA-Context)** | 3477.85 | 695.57 ± 183.82 | 0.9227 | 1.2736 |
| **Split E (Novelty Holdout)** | 3477.85 | 695.57 ± 228.84 | 0.9260 | 1.2778 |
| **Locked Dev (50 Complexes, N=295)** | **571.85** | — | **1.0506** | **1.3923** |

---

## Acceptance Gates for Stage 83
A candidate model can ONLY be submitted to the final benchmark firewall if:
1. **Gate A:** Demonstrates $\Delta SSE < 0$ vs Stage 76 on Split A out-of-fold.
2. **Gate B:** Demonstrates improvement across a majority (at least 3 of 5) protocol splits.
3. **Gate C:** Shows no single-split dominance (no single split accounts for >70% of total gain).
4. **Gate D:** Maintains non-negative gain on Split B (Structural-Family) and Split E (Novelty).
5. **Gate E:** Does not worsen RMSE on any split by > 0.01 kcal/mol.
6. **Gate F:** Zero benchmark label leakage verified via cryptographic audit.
