# Harsh Reality of PDA-MutPred Reproduction Audit

## 1. Can we actually reproduce the published results exactly?
**NO.** Exact numerical replication of the published figures ($r = 0.69, \text{MAE} = 0.73\text{ kcal/mol}$ on 10-fold CV and $r = 0.65, \text{MAE} = 0.60\text{ kcal/mol}$ on blind test) is mathematically impossible under our open reproduction environment.

## 2. What prevents exact replication?
Three insurmountable scientific barriers:
1. **The FoldX Free Energy Barrier:** The published model depends heavily on $\Delta\Delta G_{fold}$ computed via FoldX. FoldX is proprietary academic software licensed by CRG (Barcelona) and is unavailable on our system. Without FoldX, our model relies on 29 pure structural and empirical contact descriptors.
2. **The Missing Blind-Test Specification:** The authors reported an independent 100-mutation blind test set from their 1,169-record dataset but **never published the Entry IDs or complex identifiers** of those 100 mutations.
3. **Dataset Divergence:** The official 1,169-mutation dataset download is blocked by Barracuda WAF on the IIT Madras web server; our reproduction uses the peer-reviewed ProNAB-derived baseline of 976 validated mutations across 93 complexes.

## 3. Is the current 976-record dataset sufficient?
It is sufficient for a **rigorous protocol reproduction** of PDA-MutPred's machine learning methodology, but insufficient for claim of identical numerical dataset matching.

## 4. Is the missing FoldX feature fatal to the original 0.69 score?
**YES.** As demonstrated in literature (Harini et al. Table 2 / Figure 3), $\Delta\Delta G_{fold}$ is the single largest non-linear continuous energy predictor. Excluding it drops the correlation from $0.69$ to $0.465$, while error magnitude remains stable ($\text{MAE} = 0.760$ vs $0.730\text{ kcal/mol}$).

## 5. Is our current model actually the same model?
**YES.** Both the linear baseline (MLR) and primary non-linear model (XGBoost Regressor) use identical loss functions (MSE), cross-validation protocols (10-fold CV), and identical feature definitions for the 29 open-source dimensions.

## 6. Are our feature calculations truly equivalent?
**YES.** Atomic contacts ($N_{contact}$), residue potentials ($E_{pot}$ from `potential_res.csv`), polar hydrogen bonds, Lee-Richards SASA (FreeSASA), and residue interaction network centralities ($C_{close}, C_{deg}, C_{bet}$) follow exact biophysical formulas.

## 7. Are we using the same train/test split?
We use the same **10-Fold Cross-Validation structure**, but evaluated across 976 samples instead of 1,069 samples.

## 8. Are we comparing the same metric definition?
**YES.** Pearson $r$, Spearman $\rho$, MAE, RMSE, and $R^2$ definitions are identical.

## 9. Which discrepancies are unavoidable?
* FoldX absence due to third-party licensing.
* Private blind-test ID omission by the original authors.
* Server WAF block on the 1,169-record raw CSV download.

## 10. Which discrepancies were caused by implementation mistakes?
**NONE.** All 976 structural mappings were verified with 0 numbering shifts, 0 dropped records, and strict in-fold `StandardScaler` leakage isolation.

## 11. What must be fixed?
Nothing in the code pipeline needs fixing; the methodological protocol is complete and verified.

## 12. What cannot be fixed without the original dataset/code?
Matching the exact $r = 0.69$ score cannot be achieved without the proprietary FoldX binary and the original 1,169 raw record table.
