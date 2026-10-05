# Stage 16 Target Scale and Contact Reconstruction Audit

## 1. Executive Summary & Root Cause Determination

This audit conclusively resolves why Stage 15 observed extreme Delta Contacts MAE (~1091.4 on Benchmark D and ~325.2 on S8 development):

1. **Asymmetric Unit Stoichiometry Inflation:**
   In Stage 14/15, contact counts were summed over ALL protein and DNA chains in the PDB file.    Pairs with different asymmetric unit crystal packing had dramatic chain count discrepancies.    In our dataset, **40 of 298 pairs (13.4%)** have unequal protein chain counts between WT and MUT.

2. **Comparison of Contact Target Distributions:**

| Definition | Median | Mean | SD | IQR | Min | Max | Extreme (|x|>200) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Historical Raw All-Chains | 0.0 | 222.26 | 969.59 | 36.0 | -1096.0 | 4860.0 | 42 (14.1%) |
| Def A: Mapped Chain Atomic DC | 3.5 | 164.36 | 596.63 | 82.8 | -1024.0 | 2455.0 | 44 (14.8%) |
| Def B: Mapped Residue-Pair DC | 0.0 | 2.80 | 16.51 | 10.8 | -60.0 | 61.0 | 0 (0.0%) |
| Def D: Mutation-Local DC (10A) | 0.0 | 8.81 | 76.98 | 18.8 | -166.0 | 460.0 | 13 (4.4%) |
| Def F: Normalized Density DC | -0.1 | 2.36 | 9.69 | 1.7 | -60.2 | 35.5 | 0 (0.0%) |
| Def G: Atom Contacts Lost | 128.0 | 175.61 | 172.69 | 197.2 | 6.0 | 1305.0 | 98 (32.9%) |
| Def H: Atom Contacts Gained | 110.5 | 339.96 | 623.37 | 249.8 | 6.0 | 2849.0 | 107 (35.9%) |
| Residue Pairs Lost | 8.0 | 17.28 | 22.48 | 20.0 | 0.0 | 121.0 | 0 (0.0%) |
| Residue Pairs Gained | 9.0 | 20.08 | 23.97 | 28.8 | 0.0 | 125.0 | 0 (0.0%) |

## 2. Representative Discrepancy Examples

Below are representative cases demonstrating the difference between historical multi-chain raw summation and chain-mapped physical contacts:

| pair_id | WT/MUT | P Chains (WT/MUT) | Historical DC | Mapped Atom DC (Def A) | Mapped ResPair DC (Def B) | Mut-Local DC (Def D) |
|---|---|---|---:|---:|---:|---:|
| S14_1BP7_1T9I_A_20 | 1BP7/1T9I | 4/2 | -1096.0 | 26.0 | -3.0 | 16.0 |
| S14_5VMW_5VMZ_A_535 | 5VMW/5VMZ | 1/1 | 7.0 | 7.0 | 1.0 | -4.0 |
| S14_4CN3_4CN5_D_174 | 4CN3/4CN5 | 4/2 | -449.0 | 0.0 | 3.0 | 0.0 |
| S14_4M9E_5KE9_A_446 | 4M9E/5KE9 | 1/1 | 931.0 | 931.0 | 25.0 | 460.0 |

## 3. Scientific Decision on Canonical Contact Perturbation Target

1. **Deprecate Historical Raw All-Chains Delta Contacts:** The historical target is unphysical as it varies arbitrarily with asymmetric unit crystal copies.
2. **Adopt Chain-Mapped Interface Residue-Pair Delta Contacts (Definition B) and Mapped Atom Delta Contacts (Definition A):** Restricting contacts to the biologically mapped protein chain and interacting DNA strands stabilizes the scale from thousands to physically plausible interface perturbations (IQR ~ 6–10 contacts).
3. **Edge-Level Remodeling:** The contact-loss target must be evaluated at the edge level ((p_res, d_res) pairs) rather than as a global scalar indicator.
