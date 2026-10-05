# Stage 16 Forensic Target Lineage Audit Report

## 1. Executive Summary

A comprehensive forensic lineage audit was performed on all 298 validated experimental WT→MUT structure pairs, tracing the provenance from raw PDB files through coordinate alignment, atom/residue selection, contact calculation, and partition assignment.

### Provenance Counts by Partition
| Partition | Count | Percentage |
|---|---:|---:|
| STAGE15_DEV_POOL | 235 | 78.9% |
| FROZEN_STAGE10_BENCHMARK | 25 | 8.4% |
| STAGE15_BENCHMARK_D | 17 | 5.7% |
| QUARANTINE_OVERLAP | 12 | 4.0% |
| QUARANTINE_HOMOLOGY | 9 | 3.0% |

### Target Definition Forensic Discoveries

1. **Raw Multi-Chain Summation in Contact Targets:**
   `delta_contacts` in Stage 14/15 (`108_stage14_target_extraction.py`) aggregated all heavy-atom contacts across    ALL chains present in the PDB asymmetric unit without chain correspondence or assembly normalization.    As a result, pairs with different numbers of asymmetric unit copies (e.g. 2HVH octamer vs 4DQI hexamer, 1BP7 octamer vs 1T9I tetramer)    exhibited spurious contact differences exceeding 1,000 to 4,000 contacts.

2. **Coordinate Alignment Omission in C-alpha Displacement:**
   In `105_stage14_full_alignment.py` (Phase 2), while `Superimposer.set_atoms()` was called to compute RMSD,    `Superimposer.apply()` was NEVER called on the moving mutant structure. Consequently, `ca_displacement` was calculated    directly as `||r_MUT - r_WT||` using raw, unaligned crystallographic coordinates. For structures solved in different unit cell    frames or origins, raw displacement reached up to 426.3 Å, explaining the severe Cα displacement MAE on Benchmark D.

3. **Mutation-Level Aggregation Masquerading as Edge-Level Contact Loss:**
   In Stage 15, `contact_loss_transition` was computed as a pair-level binary flag (`1 if contacts_lost > 0 else 0`).    AUROC was evaluated on this pair-level indicator rather than on individual candidate structural interface contact edges.    This previous metric is scientifically **INVALID** and must be deprecated and rebuilt on true edge pairs.

## 2. Lineage Integrity Verification

- WT PDB Files Found: 298 / 298
- MUT PDB Files Found: 298 / 298
- PDB SHA-256 Hashes Computed: 298 WT and 298 MUT

## 3. High-Discrepancy Cases Identified in Audit

| pair_id | WT_PDB | MUT_PDB | quality_tier | partition | delta_contacts_raw | ca_displacement_raw |
|---|---|---|---|---|---:|---:|
| S13_2GIG_2GIE | 2GIG | 2GIE | SILVER | QUARANTINE_OVERLAP | 1385.0 | 202.38 |
| S14_1BP7_1T9I_A_20 | 1BP7 | 1T9I | SILVER | QUARANTINE_HOMOLOGY | -1096.0 | 132.99 |
| S14_2HVH_4DQI_A_710 | 2HVH | 4DQI | GOLD | STAGE15_DEV_POOL | 4452.0 | 0.54 |
| S14_2HVH_4DQP_A_710 | 2HVH | 4DQP | GOLD | STAGE15_DEV_POOL | 4380.0 | 48.18 |
| S14_4R2E_5KL6_A_369 | 4R2E | 5KL6 | GOLD | QUARANTINE_HOMOLOGY | 1192.0 | 295.60 |
| S14_2HVI_4DQP_A_710 | 2HVI | 4DQP | GOLD | STAGE15_DEV_POOL | 4003.0 | 47.70 |
| S14_1XSN_4K4G_A_543 | 1XSN | 4K4G | GOLD | STAGE15_DEV_POOL | 2020.0 | 67.09 |
| S14_1IO4_3WTT_C_94 | 1IO4 | 3WTT | SILVER | QUARANTINE_OVERLAP | 512.0 | 40.28 |
| S14_2HMI_3KLF_A_258 | 2HMI | 3KLF | BRONZE | STAGE15_DEV_POOL | 1862.0 | 148.50 |
| S14_1BP7_1T9J_A_47 | 1BP7 | 1T9J | SILVER | QUARANTINE_HOMOLOGY | -1056.0 | 130.17 |
| S14_1NK0_4DQI_A_598 | 1NK0 | 4DQI | SILVER | STAGE15_DEV_POOL | 4823.0 | 140.65 |
| S14_2HHU_4DQI_A_598 | 2HHU | 4DQI | SILVER | STAGE15_DEV_POOL | 4841.0 | 140.47 |
| S14_2HHU_4DQP_A_598 | 2HHU | 4DQP | SILVER | STAGE15_DEV_POOL | 4769.0 | 132.44 |
| S14_2ER8_2ERG_B_50 | 2ER8 | 2ERG | BRONZE | STAGE15_DEV_POOL | -636.0 | 73.53 |
| S14_1NJZ_4DQI_A_598 | 1NJZ | 4DQI | SILVER | STAGE15_DEV_POOL | 4860.0 | 140.41 |
| S14_1NJZ_4DQP_A_598 | 1NJZ | 4DQP | SILVER | STAGE15_DEV_POOL | 4788.0 | 132.50 |
| S14_1T05_3KLF_B_172 | 1T05 | 3KLF | BRONZE | STAGE15_DEV_POOL | 1786.0 | 132.76 |
| S14_4M9E_5KE9_A_446 | 4M9E | 5KE9 | GOLD | STAGE15_BENCHMARK_D | 931.0 | 174.33 |
| S14_3HT3_4DS5_A_713 | 3HT3 | 4DS5 | GOLD | STAGE15_DEV_POOL | 4192.0 | 3.31 |
| S14_1L5U_4DQI_A_598 | 1L5U | 4DQI | SILVER | STAGE15_DEV_POOL | 4774.0 | 140.32 |
| S14_1L5U_4DQP_A_598 | 1L5U | 4DQP | SILVER | STAGE15_DEV_POOL | 4702.0 | 132.50 |
| S14_1NK0_4DQP_A_598 | 1NK0 | 4DQP | SILVER | STAGE15_DEV_POOL | 4751.0 | 132.49 |
| S14_1JK1_4X9J_A_120 | 1JK1 | 4X9J | GOLD | QUARANTINE_OVERLAP | 810.0 | 66.36 |
| S14_2HVI_4DQI_A_710 | 2HVI | 4DQI | GOLD | STAGE15_DEV_POOL | 4075.0 | 0.69 |


