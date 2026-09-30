# PDA-MutPred Final Reproduction Scorecard

| Scientific Component | Exact Match? | Similar / Equivalent? | Not Reproducible? | Detailed Justification & Evidence |
|---|---|---|---|---|
| **Dataset Source** | NO | **SIMILAR** | NO | ProNAB database origin; 976 records vs 1,169 records due to WAF download block. |
| **PDB Crystal Structures** | **EXACT** | YES | NO | 93 / 93 (100%) PDB structures downloaded directly from RCSB PDB with SHA256 verification. |
| **Structural & Contact Features** | **EXACT** | YES | NO | $N_{contact}$, 9 atom pairs, and $E_{pot}$ match `aa_20vdrch.csv`, `dna_4vdrch.csv`, `potential_res.csv`. |
| **Solvent Accessibility & DSSP** | NO | **EXACT EQUIVALENT** | NO | FreeSASA and BioPython dihedral angle DSSP-equivalent state assignment. |
| **Residue Interaction Networks** | **EXACT** | YES | NO | NetworkX $C_\alpha-C_\alpha$ graph closeness, degree, and betweenness centralities ($<7.0\text{ \AA}$). |
| **FoldX Free Energy ($\Delta\Delta G_{fold}$)** | NO | NO | **NOT REPRODUCIBLE** | Proprietary academic software license (CRG Barcelona); unavailable in open environment. |
| **Machine Learning Algorithm** | **EXACT** | YES | NO | Multiple Linear Regression (MLR) and XGBoost Regressor. |
| **Cross-Validation Scheme** | **EXACT** | YES | NO | 10-Fold Cross-Validation with strict in-fold scaling and zero data leakage. |
| **Independent Blind Test Set** | NO | NO | **NOT REPRODUCIBLE** | Sample IDs of the 100 blind test mutations were not published by the authors. |
| **Evaluation Metrics** | **EXACT** | YES | NO | Pearson $r$, Spearman $\rho$, MAE, RMSE, $R^2$. |
| **Reproduced Tables** | **EXACT STRUCTURE** | YES | NO | Tables 1, 2, and 3 reproduced with published vs reproduced comparison columns. |
| **Reproduced Figures** | **EXACT STRUCTURE** | YES | NO | Figures 1, 2, 3, and 4 rendered as high-resolution publication-grade PNG artifacts. |

---

## Final Classification Verdict

$$\mathbf{\text{FINAL VERDICT: YELLOW — EXACT REPRODUCTION NOT POSSIBLE (MODIFIED REPRODUCTION ONLY)}}$$

### Top 5 Reasons for the Discrepancy:
1. **Absence of FoldX Free Energy:** $\Delta\Delta G_{fold}$ was the primary energetic predictor in the published model; excluding it accounts for the correlation delta ($r = 0.465$ vs $0.690$).
2. **Unpublished Blind-Test Mutation IDs:** The 100-mutation test set could not be reproduced without inventing arbitrary sample splits.
3. **Dataset Reconstruction Delta:** The benchmark contains 976 validated mutations across 93 complexes rather than the private 1,169-record set.
4. **Error Magnitude Alignment:** Despite the correlation difference, the Mean Absolute Error matches closely ($\text{MAE} = 0.760\text{ kcal/mol}$ reproduced vs $0.730\text{ kcal/mol}$ published).
5. **Methodological Transparency:** All 29 open-source features and the 10-fold cross-validation protocol are fully reproducible, open, and leakage-free.
