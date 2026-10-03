# STAGE 71-76 INPUT DEPENDENCY CHAIN AUDIT

| Input / Column | Consuming Stage | How Generated | Computable from Struct+Mut? | Label-Dependent? | Notes / Flags |
| :--- | :--- | :--- | :--- | :--- | :--- |
| y_true | Stage 71 (Axis A & B) | Experimental ddG measurement label from curated dev table | NO | YES | FLAG: Oracle advantage distillation A_k = (y - y_s66)^2 - (y - y_k)^2 directly computed on training folds |
| y_stage66 (pred_s66) | Stage 71, Stage 72, Stage 73, Stage 74, Stage 75, Stage 76 | Stage 66 champion prediction table (results/stage66/STAGE66_PREDICTIONS.csv) | NO | YES | FLAG: Pre-saved array from Stage 66 legacy cascade; not recomputable on fresh complexes without entire Stage 1-66 pipeline |
| STAGE70_EXPERT_PREDICTIONS_OOF (pred_a_maml..pred_d_cross) | Stage 71 (Axis A-G) | 15 candidate expert models trained across Stages 50-70 | NO | YES | FLAG: 15 legacy prediction columns; required pre-saved arrays from older stages |
| stage71_coral_adapter (Ct, mu_t) | Stage 71, Stage 72 | CORAL domain adaptation covariance matrix fitted on dev vs benchmark unlabeled features | NO | NO | Transductive feature: fit using unlabeled benchmark structure features |
| g_delta (delta_degree, betweenness, density) | Stage 76 | Graph network analysis of WT vs mutant residue contact networks | YES | NO | Pure structural topology feature |
| g_bott (core_bottleneck, dna_bottleneck, composite) | Stage 76 | Shortest-path graph bottlenecks between mutation site and DNA/interface | YES | NO | Pure structural network feature |
| cf (delta_c_charge, delta_c_dna, counterfactual_stability) | Stage 76 | Mechanism-conditional counterfactual energy deltas | YES | NO | Biophysical mechanism decomposition |
| y_stage75 | Stage 76 (Script 11 Residual Boost) | Stage 75 ensemble output (results/stage75/STAGE75_OOF_PREDICTIONS.csv) | NO | YES | FLAG: Base prediction upon which Stage 76 adds its boost; inherits Stage 71-75 dependency chain |

