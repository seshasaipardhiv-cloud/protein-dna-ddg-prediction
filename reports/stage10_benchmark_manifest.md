# Stage 10 Benchmark Manifest & Tier Specification

**Frozen Manifest SHA-256:** `51db0fa2dd31`  
**Parent Stage 9 Manifest SHA-256:** `d537a0454d5a`  
**Date Locked:** 2026-10-04  

---

## 1. Benchmark Tier Architecture

| Benchmark Tier | Formal Definition | Eligible N | Eligible PDBs | Generalization Regime Measured | Operational Status |
|---|---|---|---|---|---|
| **Benchmark A** | **Complex-Unseen**<br>Test crystal structures completely absent from training via graph-component isolation | **26** | **12** | Structural complex generalization (fold/interface level) | **ACTIVE CANONICAL BENCHMARK** |
| **Benchmark B** | **Strict Sequence-Unseen**<br>No test protein chain may share $\ge$30% sequence identity to any training protein chain | **0** | **0** | Genuine sequence-zero-shot structural prediction | **EMPTY — Dataset does not support strict 30% split** |
| **Benchmark C** | **Ultra-Strict Sequence-Unseen**<br>Protein identity <25%, independent DNA similarity, no homologous complex | **0** | **0** | Ultra-strict sequence & family generalization | **EMPTY — Insufficient experimental data** |

---

## 2. Benchmark A Membership (N=26 mutation events, 12 PDBs)

All 26 events are experimentally characterized protein–DNA complexes completely absent from training.

| Mutation Event ID | Pair ID | WT PDB | Mut PDB | Protein Chain | DNA Chain | Mutation | Protein Max Identity to Training | Nearest Training Chain |
|---|---|---|---|---|---|---|---|---|
| `1A73_A_98_H_Q` | `1A73_A_98_H_Q_2O6M_A` | **1A73** | 2O6M | A | C/D | H98Q | **38.27%** | 6LQF_A |
| `1A73_B_98_H_Q` | `1A73_B_98_H_Q_2O6M_A` | **1A73** | 2O6M | B | C/D | H98Q | **38.27%** | 6LQF_A |
| `1AAY_A_120_D_A` | `1AAY_A_120_D_A_1JK1_A` | **1AAY** | 1JK1 | A | B/C | D120A | **40.30%** | 2ER8_B |
| `1U0C_A_33_C_H` | `1U0C_A_33_C_H_1U0D_A` | **1U0C** | 1U0D | A | C/D | C33H | **98.68%** | 1G9Z_A |
| `1U0C_B_333_C_H` | `1U0C_B_333_C_H_1U0D_B` | **1U0C** | 1U0D | B | C/D | C333H | **98.68%** | 1G9Z_A |
| `2GIH_A_138_F_Q` | `2GIH_A_138_F_Q_1TW8_A` | **2GIH** | 1TW8 | A | E/F | F138Q | **43.64%** | 2NTZ_B |
| `2GIH_A_138_F_Q` | `2GIH_A_138_F_Q_1TW8_C` | **2GIH** | 1TW8 | A | E/F | F138Q | **43.64%** | 2NTZ_B |
| `2GIH_A_138_F_Q` | `2GIH_A_138_F_Q_2GIE_A` | **2GIH** | 2GIE | A | E/F | F138Q | **43.64%** | 2NTZ_B |
| `2GIH_A_138_F_Q` | `2GIH_A_138_F_Q_2GIE_C` | **2GIH** | 2GIE | A | E/F | F138Q | **43.64%** | 2NTZ_B |
| `3KXT_A_5_M_K` | `3KXT_A_5_M_K_6A2I_A` | **3KXT** | 6A2I | A | B/C | M5K | **98.21%** | 3LWI_B |
| `3WTS_F_94_K_L` | `3WTS_F_94_K_L_1HJC_A` | **3WTS** | 1HJC | F | D/E | K94L | **40.21%** | 2UZK_A |
| `3WTS_F_94_K_L` | `3WTS_F_94_K_L_1HJC_D` | **3WTS** | 1HJC | F | D/E | K94L | **40.21%** | 2UZK_A |
| `3WTT_F_94_K_L` | `3WTT_F_94_K_L_1HJC_A` | **3WTT** | 1HJC | F | D/E | K94L | **40.21%** | 2UZK_A |
| `3WTT_F_94_K_L` | `3WTT_F_94_K_L_1HJC_D` | **3WTT** | 1HJC | F | D/E | K94L | **40.21%** | 2UZK_A |
| `6B0Q_D_342_M_R` | `6B0Q_D_342_M_R_6B0R_A` | **6B0Q** | 6B0R | D | E/F | M342R | **42.53%** | 2KO0_A |
| `1CRX_A_173_R_K` | `1CRX_A_173_R_K_1XO0_A` | **1CRX** | 1XO0 | A | C/D | R173K | **52.76%** | 7CC9_B |
| `1CRX_A_173_R_K` | `1CRX_A_173_R_K_1XO0_B` | **1CRX** | 1XO0 | A | C/D | R173K | **52.76%** | 7CC9_B |
| `1OUQ_B_173_R_K` | `1OUQ_B_173_R_K_1XO0_A` | **1OUQ** | 1XO0 | B | C/D | R173K | **52.76%** | 7CC9_B |
| `1OUQ_B_173_R_K` | `1OUQ_B_173_R_K_1XO0_B` | **1OUQ** | 1XO0 | B | C/D | R173K | **52.76%** | 7CC9_B |
| `1OUQ_F_173_R_K` | `1OUQ_F_173_R_K_1XO0_A` | **1OUQ** | 1XO0 | F | C/D | R173K | **52.76%** | 7CC9_B |
| `1OUQ_F_173_R_K` | `1OUQ_F_173_R_K_1XO0_B` | **1OUQ** | 1XO0 | F | C/D | R173K | **52.76%** | 7CC9_B |
| `1XNS_A_173_R_K` | `1XNS_A_173_R_K_1XO0_A` | **1XNS** | 1XO0 | A | C/D | R173K | **52.76%** | 7CC9_B |
| `1XNS_A_173_R_K` | `1XNS_A_173_R_K_1XO0_B` | **1XNS** | 1XO0 | A | C/D | R173K | **52.76%** | 7CC9_B |
| `1XNS_B_173_R_K` | `1XNS_B_173_R_K_1XO0_A` | **1XNS** | 1XO0 | B | C/D | R173K | **52.76%** | 7CC9_B |
| `1XNS_B_173_R_K` | `1XNS_B_173_R_K_1XO0_B` | **1XNS** | 1XO0 | B | C/D | R173K | **52.76%** | 7CC9_B |
| `2VS8_A_20_G_S` | `2VS8_A_20_G_S_5AKM_A` | **2VS8** | 5AKM | A | B/C/D/E | G20S | **38.82%** | 5HR9_B |

---

## 3. Strict 30% Threshold Exclusion Accounting (Part D)

| Category | Count | Complexes / Details |
|---|---|---|
| Total test PDB complexes evaluated | 12 | 1A73, 1AAY, 1CRX, 1OUQ, 1U0C, 1XNS, 2GIH, 2VS8, 3KXT, 3WTS, 3WTT, 6B0Q |
| Total test mutation events evaluated | 26 | All 26 co-crystal pairs |
| **Excluded by $\ge$30% sequence identity** | **26 events (12 PDBs)** | All 15 protein chains share 38.27%–98.68% identity with training data |
| Excluded by missing structure | 0 | None |
| Excluded by target extraction failure | 0 | None |
| **Remaining strictly sequence-unseen events** | **0** | **The available dataset does not currently support a valid strict 30%-identity benchmark** |

---

## 4. Sequence Alignment Methodology

Pairwise global alignment was performed using Biopython global alignment (`pairwise2.align.globalms`, match=2, mismatch=−1, gap-open=−10, gap-extend=−0.5).  
Sequence identity is computed as:
$$
\text{Identity} = \frac{\text{Identical Residues}}{\min(\text{len}(A), \text{len}(B))}
$$
Across all 15 test protein chains, the minimum identity to any training chain is **38.27%** (1A73 chains A/B $\to$ 6LQF chain A), and the maximum is **98.68%** (1U0C chains A/B $\to$ 1G9Z chain A). Mean identity is **55.10%**.
