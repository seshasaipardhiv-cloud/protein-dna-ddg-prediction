# Stage 9 Benchmark Reconstruction Report

## Executive Summary

As part of the Stage 9 Primary Objective (Benchmark-Integrity Audit), the final unseen-complex experimental benchmark has been reconstructed directly from raw data, structure inventories, mutation registries, and graph-component split tables.

This audit establishes the ground-truth physical composition of the frozen benchmark, independent of prior narrative claims.

---

## 1. Physical Composition of the Frozen Benchmark

The canonical frozen benchmark consists of:
- **Total Test Pairs ($N$):** Exactly **26** experimental mutant pairs (all Tier A experimental co-crystal structures).
- **Unique WT PDB Structures:** Exactly **12** unique WT crystal structures.
- **Unique MUT PDB Structures:** Exactly **10** unique mutant crystal structures.
- **Unique Biological Mutation Events:** Exactly **16** distinct mutation events (SHA-256 hash: `d7108b73f1b6`).
- **Pair Identity Hash:** SHA-256 `c3f82293a711a8334c3cc2fe13dc00c8b25b04d90003de5b49d0cbbdc904f0a9`.
- **Graph Connected Components:** **9** completely isolated components in the structural interaction graph.
- **Assigned Sequence Clusters (`cluster_30`):** **10** distinct cluster IDs.

---

## 2. Inventory of the 26 Frozen Mutation Events

| Mutation Event ID | Pair ID | WT PDB | MUT PDB | Prot Chain | DNA Chain | Residue | Mutation | Component ID | Sequence Id to Train |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1A73_A_98_H_Q` | `1A73_A_98_H_Q_2O6M_A` | 1A73 | 2O6M | A | C/D | 98 | H98Q | 0 | 38.27% |
| `1A73_B_98_H_Q` | `1A73_B_98_H_Q_2O6M_A` | 1A73 | 2O6M | B | C/D | 98 | H98Q | 0 | 38.27% |
| `1AAY_A_120_D_A` | `1AAY_A_120_D_A_1JK1_A` | 1AAY | 1JK1 | A | B/C | 120 | D120A | 1 | 40.30% |
| `1U0C_A_33_C_H` | `1U0C_A_33_C_H_1U0D_A` | 1U0C | 1U0D | A | C/D | 33 | C33H | 8 | 98.68% |
| `1U0C_B_333_C_H` | `1U0C_B_333_C_H_1U0D_B` | 1U0C | 1U0D | B | C/D | 333 | C333H | 8 | 98.68% |
| `2GIH_A_138_F_Q` | `2GIH_A_138_F_Q_1TW8_A` | 2GIH | 1TW8 | A | E/F | 138 | F138Q | 9 | 43.64% |
| `2GIH_A_138_F_Q` | `2GIH_A_138_F_Q_1TW8_C` | 2GIH | 1TW8 | A | E/F | 138 | F138Q | 9 | 43.64% |
| `2GIH_A_138_F_Q` | `2GIH_A_138_F_Q_2GIE_A` | 2GIH | 2GIE | A | E/F | 138 | F138Q | 9 | 43.64% |
| `2GIH_A_138_F_Q` | `2GIH_A_138_F_Q_2GIE_C` | 2GIH | 2GIE | A | E/F | 138 | F138Q | 9 | 43.64% |
| `3KXT_A_5_M_K` | `3KXT_A_5_M_K_6A2I_A` | 3KXT | 6A2I | A | B/C | 5 | M5K | 11 | 98.21% |
| `3WTS_F_94_K_L` | `3WTS_F_94_K_L_1HJC_A` | 3WTS | 1HJC | F | D/E | 94 | K94L | 13 | 40.21% |
| `3WTS_F_94_K_L` | `3WTS_F_94_K_L_1HJC_D` | 3WTS | 1HJC | F | D/E | 94 | K94L | 13 | 40.21% |
| `3WTT_F_94_K_L` | `3WTT_F_94_K_L_1HJC_A` | 3WTT | 1HJC | F | D/E | 94 | K94L | 13 | 40.21% |
| `3WTT_F_94_K_L` | `3WTT_F_94_K_L_1HJC_D` | 3WTT | 1HJC | F | D/E | 94 | K94L | 13 | 40.21% |
| `6B0Q_D_342_M_R` | `6B0Q_D_342_M_R_6B0R_A` | 6B0Q | 6B0R | D | E/F | 342 | M342R | 16 | 42.53% |
| `1CRX_A_173_R_K` | `1CRX_A_173_R_K_1XO0_A` | 1CRX | 1XO0 | A | C/D | 173 | R173K | 18 | 52.76% |
| `1CRX_A_173_R_K` | `1CRX_A_173_R_K_1XO0_B` | 1CRX | 1XO0 | A | C/D | 173 | R173K | 18 | 52.76% |
| `1OUQ_B_173_R_K` | `1OUQ_B_173_R_K_1XO0_A` | 1OUQ | 1XO0 | B | C/D | 173 | R173K | 18 | 52.76% |
| `1OUQ_B_173_R_K` | `1OUQ_B_173_R_K_1XO0_B` | 1OUQ | 1XO0 | B | C/D | 173 | R173K | 18 | 52.76% |
| `1OUQ_F_173_R_K` | `1OUQ_F_173_R_K_1XO0_A` | 1OUQ | 1XO0 | F | C/D | 173 | R173K | 18 | 52.76% |
| `1OUQ_F_173_R_K` | `1OUQ_F_173_R_K_1XO0_B` | 1OUQ | 1XO0 | F | C/D | 173 | R173K | 18 | 52.76% |
| `1XNS_A_173_R_K` | `1XNS_A_173_R_K_1XO0_A` | 1XNS | 1XO0 | A | C/D | 173 | R173K | 18 | 52.76% |
| `1XNS_A_173_R_K` | `1XNS_A_173_R_K_1XO0_B` | 1XNS | 1XO0 | A | C/D | 173 | R173K | 18 | 52.76% |
| `1XNS_B_173_R_K` | `1XNS_B_173_R_K_1XO0_A` | 1XNS | 1XO0 | B | C/D | 173 | R173K | 18 | 52.76% |
| `1XNS_B_173_R_K` | `1XNS_B_173_R_K_1XO0_B` | 1XNS | 1XO0 | B | C/D | 173 | R173K | 18 | 52.76% |
| `2VS8_A_20_G_S` | `2VS8_A_20_G_S_5AKM_A` | 2VS8 | 5AKM | A | B/C/D/E | 20 | G20S | 21 | 38.82% |

---

## 3. Dataset Split Partition Summary

The full master structural dataset contains 1,128 records partitioned as follows:
- **Clean Training Folds (`train_fold_0` to `4`):** 861 computational mutant pairs.
- **Development Experimental Cohort (`development_experimental_dev`):** 152 experimental mutant pairs.
- **Quarantined Homologous Pairs (`excluded_homology_to_test`):** 89 computational mutant pairs generated on WT complexes belonging to the test components.
- **Canonical Frozen Benchmark (`final_experimental_test`):** 26 experimental mutant pairs.

**Clean Development Pool (Valid for training & tuning):**
$$N_{\text{clean\_dev}} = 861 + 152 = 1,013 \text{ pairs}$$
The 89 quarantined pairs MUST NEVER be included in model training, hyperparameter selection, or retrieval indices.
