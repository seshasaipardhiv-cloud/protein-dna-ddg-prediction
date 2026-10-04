# Stage 14: Proposed Sequence-Unseen Benchmark D

## 1. Motivation & Selection Criteria
Benchmark D is designed as a **strict sequence-zero-shot evaluation set** to test genuine out-of-distribution generalization in protein-DNA perturbation modeling.

Criteria for inclusion:
1. **Experimentally determined** paired WT and MUT structures (X-ray / Cryo-EM).
2. **Strict sequence dissimilarity:** Protein sequence identity < 30% to all historical training structures.
3. **Zero benchmark leakage:** Zero overlap with frozen test PDBs, complexes, or homologs (`SAFE_FUTURE_TRAIN`).
4. **High structural quality:** GOLD (<=2.5A) or SILVER (<=3.0A) resolution.
5. **Resolved DNA interface** and validated mutation site.

## 2. Benchmark D Candidate Pool Composition
- Total Candidate Pairs: **17**
- Unique Wild-Type PDBs: **15**
- Unique Mutant PDBs: **14**

### Quality Distribution
| Quality Tier | Candidate Count | Percentage |
| :--- | :---: | :---: |
| **GOLD** | 13 | 76.5% |
| **SILVER** | 4 | 23.5% |

### Candidate Pool Inventory
| Pair ID | WT PDB | MUT PDB | Quality | Seq Identity to Train | Closest Train PDB |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `S14_5VMW_5VMZ_A_535` | `5VMW` | `5VMZ` | GOLD | 17.4% | `4GAT` |
| `S14_3NGZ_3NH0_B_92` | `3NGZ` | `3NH0` | GOLD | 19.7% | `1EMH` |
| `S14_3Q0D_3Q0F_X_435` | `3Q0D` | `3Q0F` | SILVER | 19.6% | `3SM4` |
| `S14_3BRD_3BRF_A_379` | `3BRD` | `3BRF` | GOLD | 20.1% | `1MHT` |
| `S14_5CBX_5CBY_E_425` | `5CBX` | `5CBY` | GOLD | 19.2% | `1BDV` |
| `S14_1AZ0_1BUA_B_97` | `1AZ0` | `1BUA` | GOLD | 19.5% | `1CKQ` |
| `S14_5KE6_5KE9_A_446` | `5KE6` | `5KE9` | GOLD | 17.6% | `2HDD` |
| `S14_4CN3_4CN5_D_174` | `4CN3` | `4CN5` | GOLD | 19.2% | `4IVZ` |
| `S14_3LSP_3LSR_A_185` | `3LSP` | `3LSR` | SILVER | 18.5% | `3Q8L` |
| `S14_4CN3_4CN7_D_174` | `4CN3` | `4CN7` | GOLD | 19.2% | `4IVZ` |
| `S14_1NG9_1W7A_A_697` | `1NG9` | `1W7A` | SILVER | 19.3% | `3HT3` |
| `S14_4F6N_5VMZ_A_535` | `4F6N` | `5VMZ` | SILVER | 16.7% | `4GAT` |
| `S14_4M9E_5KE9_A_446` | `4M9E` | `5KE9` | GOLD | 17.6% | `2HDD` |
| `S14_4CN2_4CN3_D_174` | `4CN2` | `4CN3` | GOLD | 19.8% | `4IVZ` |
| `S14_5HR9_5HRI_A_0` | `5HR9` | `5HRI` | GOLD | 19.3% | `1EMH` |
| `S14_5HR9_5HRL_A_0` | `5HR9` | `5HRL` | GOLD | 19.3% | `1EMH` |
| `S14_5VMU_5VMZ_A_535` | `5VMU` | `5VMZ` | GOLD | 17.4% | `4GAT` |
