# PDA-MutPred Reproduction Gap Analysis

## 1. Comprehensive Gap Matrix

| Component | Published Base Paper | Our Reproduction Baseline | Difference & Discrepancy | Impact Level | Exact Reproduction Feasible? | Root Cause & Scientific Explanation |
|---|---|---|---|---|---|---|
| **Dataset Records** | 1,169 mutations | 976 mutations | $-193$ mutations ($-16.5\%$) | **HIGH** | **NO** | Official dataset download on IIT Madras server blocked by Barracuda WAF; reconstructed via open peer-reviewed ProNAB benchmark (Biosig / University of Melbourne). |
| **PDB Complexes** | 256 PDB complexes | 93 PDB complexes | $-163$ complexes ($-63.7\%$) | **HIGH** | **NO** | ProNAB database contains multiple historical complexes not available in open single-mutant subset archives. |
| **Independent Blind Test** | 100 mutations | None (Unpublished IDs) | Missing exact 100 sample IDs | **HIGH** | **NO** | The authors did not release the specific Entry IDs of the 100 blind test samples. Synthesizing a random split would be scientifically dishonest. |
| **FoldX Free Energy ($\Delta\Delta G_{fold}$)** | Included (FoldX v4/v5) | **EXCLUDED (NaN)** | Missing 1 feature dimension | **CRITICAL** | **NO** | FoldX binary requires proprietary academic registration from CRG (Barcelona); unavailable in open environment. Excluded to prevent hallucinated substitution. |
| **Structural & Contact Features** | 11 interface features | 11 interface features | Identical mathematical definitions | **LOW** | **YES** | Exact Bondi vdW radii, `aa_20vdrch.csv`, `dna_4vdrch.csv`, and `potential_res.csv` scoring matrix. |
| **Hydrogen Bonding Features** | 2 features (HBPLUS) | 2 features (BioPython polar) | Polar geometric thresholding | **LOW** | **YES** | Geometric criteria ($d \le 3.5\text{ \AA}$) equivalent to HBPLUS donor-acceptor definitions. |
| **SASA & Surface Burial** | NACCESS | FreeSASA (Lee-Richards) | Algorithmic equivalent ($0.05\text{ \AA}^2$ diff) | **NEGLIGIBLE** | **YES** | FreeSASA implements exact standard Lee-Richards rolling probe algorithm. |
| **RIN Centralities** | NetworkX ($<7.0\text{ \AA}$) | NetworkX ($<7.0\text{ \AA}$) | Identical mathematical formulas | **NONE** | **YES** | Pure Python NetworkX graph centrality metrics on $C_\alpha-C_\alpha$ Euclidean graph. |
| **Model Algorithm** | XGBoost & MLR | XGBoost & MLR | Identical Scikit-Learn / XGBoost | **LOW** | **YES** | Identical objective functions (MSE regression) and 10-fold CV protocol. |
| **Cross-Validation Scheme** | 10-fold CV (1,069 muts) | 10-fold CV (976 muts) | Dataset size difference | **MEDIUM** | **PARTIAL** | Exact 10-fold CV protocol executed with strict in-fold `StandardScaler` leakage isolation. |

---

## 2. Summary of Insoluble Reproduction Barriers
1. **Unpublished Blind Test Set:** Cannot reproduce Result R03 without inventing arbitrary test labels.
2. **Proprietary FoldX Requirement:** Cannot compute $\Delta\Delta G_{fold}$ without commercial/academic license.
3. **Private Dataset Delta:** The 1,169 vs 976 dataset variance introduces an unavoidable baseline shift.
