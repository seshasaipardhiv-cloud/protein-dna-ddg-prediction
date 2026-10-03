# STAGE 66-76 CASCADE FOLD-CONSISTENCY AUDIT

| Stage | Primary Script / File | Split Definition | N_splits | Group Column | Shuffle / Random State | Reused Fold Indices File? | Identical to Final Dev GroupKFold? |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Stage 66 | results/stage66/STAGE66_PREDICTIONS.csv | Pre-saved legacy array (results/stage66/STAGE66_PREDICTIONS.csv) | 5 | complex_id | shuffle=False, seed=None | NO (computed dynamically) | UNKNOWN (Source script cleaned up in Stage 77; inherited by Stage 70) |
| Stage 70 (Experts) | results/stage70/stage70_aligned_dev.parquet | Pre-computed 'fold' column in stage70_aligned_dev (5 folds, unbalanced) | 5 | complex_id | shuffle=False, seed=None | NO (computed dynamically) | NO (Saved fold column: [170, 223, 257, 246, 284]) |
| Stage 71 | scripts/stage71_teacher_oracle_breakthrough/04_axis_a_residual_distillation.py | GroupKFold(n_splits=5, groups=df_dev['complex_id']) | 5 | df_dev['complex_id'] | shuffle=False, seed=42 | NO (computed dynamically) | YES (Fresh GroupKFold(5, groups=complex_id) on dev rows: 236/fold) |
| Stage 72 | scripts/stage72_tail_operator_breakthrough/11_multi_scale_combination.py | GroupKFold(n_splits=N/A, groups=N/A) | N/A | N/A | shuffle=N/A, seed=N/A | NO (recomputed dynamically) | YES (Fresh GroupKFold(5, groups=complex_id) on dev rows: 236/fold) |
| Stage 73 | scripts/stage73_extreme_event_energy_field/05_extreme_event_energy_field.py | GroupKFold(n_splits=N/A, groups=N/A) | N/A | N/A | shuffle=N/A, seed=N/A | NO (recomputed dynamically) | YES (Fresh GroupKFold(5, groups=complex_id) on dev rows: 236/fold) |
| Stage 74 | scripts/stage74_transductive_relative_error_field/10_relative_absolute_anchor.py | GroupKFold(n_splits=5, groups=complexes_dev) | 5 | complexes_dev | shuffle=False, seed=None | NO (computed dynamically) | YES (Fresh GroupKFold(5, groups=complex_id) on dev rows: 236/fold) |
| Stage 75 | scripts/stage75_mechanism_conditional_residual_field/08_counterfactual_mechanism.py | GroupKFold(n_splits=N/A, groups=N/A) | N/A | N/A | shuffle=N/A, seed=N/A | NO (recomputed dynamically) | YES (Fresh GroupKFold(5, groups=complex_id) on dev rows: 236/fold) |
| Stage 76 | scripts/stage76_counterfactual_mechanism_graph/11_residual_boost.py | GroupKFold(n_splits=5, groups=complex_id) | 5 | complex_id | shuffle=False, seed=42 | NO (computed dynamically) | YES (Fresh GroupKFold(5, groups=complex_id) on dev rows: 236/fold) |

