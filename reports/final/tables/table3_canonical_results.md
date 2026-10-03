# Table 3: Reconciled Canonical Results

| benchmark | target | metric | stage | value | N | complex_count | maximum_training_identity | CI | status | source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Historical (Legacy Benchmark) | Delta Contacts | Spearman | Stage 8 (Reconciled) | 0.3289 | 26 | 12 | 98.68% (1U0C) | [-0.5206, 0.8560] | HOMOLOGY_CONFOUNDED | reports/stage9_reconciled_metrics.csv |
| Historical (Legacy Benchmark) | Delta HBonds | Spearman | Stage 8 (Reconciled) | 0.5793 | 26 | 12 | 98.68% (1U0C) | [-0.0979, 0.7818] | HOMOLOGY_CONFOUNDED | reports/stage9_reconciled_metrics.csv |
| Historical (Legacy Benchmark) | DNA Major Groove Change | Spearman | Stage 9 Champion | 0.4697 | 26 | 12 | 98.68% (1U0C) | [-0.2228, 0.7857] | COMPLEX_UNSEEN_ONLY | reports/stage9_bootstrap.csv |
| Historical (Legacy Benchmark) | Edge Contact-Loss | AUROC | Stage 9 Champion | 0.8808 | 849 | 12 | 98.68% (1U0C) | [0.8583, 0.9312] | COMPLEX_UNSEEN_ONLY | reports/stage9_bootstrap.csv |
| Historical (Legacy Benchmark) | Edge Contact-Loss | Brier Score | Stage 9 Champion | 0.0688 | 849 | 12 | 98.68% (1U0C) | [0.0436, 0.0862] | COMPLEX_UNSEEN_ONLY | reports/stage9_bootstrap.csv |
| Historical (Legacy Benchmark) | Edge Contact-Gain | AUROC | Stage 8 (Reconciled) | 0.717 | 849 | 12 | 98.68% (1U0C) | [0.5994, 0.9552] | HOMOLOGY_CONFOUNDED | reports/stage9_reconciled_metrics.csv |
| Historical (Legacy Benchmark) | Internal Deformation | Spearman | Stage 7 (Reconciled) | 0.2115 | 26 | 12 | 98.68% (1U0C) | [-0.0907, 0.8370] | HOMOLOGY_CONFOUNDED | reports/stage9_reconciled_metrics.csv |
| Benchmark B (Strict Sequence-Unseen <30%) | All Structural Targets | All Metrics | Stage 10 (Audit) | nan | 0 | 0 | <30.00% | nan | EMPTY_DATASET_DOES_NOT_SUPPORT | reports/stage10_sequence_identity_audit.csv |
| Benchmark C (Ultra-Strict <25%) | All Structural Targets | All Metrics | Stage 10 (Audit) | nan | 0 | 0 | <25.00% | nan | EMPTY_DATASET_DOES_NOT_SUPPORT | reports/stage10_sequence_identity_audit.csv |
| Benchmark A (Complex-Unseen) | Delta Contacts | Spearman | Stage 10 B9 | -0.0127 | 26 | 12 | 98.68% (1U0C) | [-0.5575, 0.4558] | COMPLEX_UNSEEN_ONLY | reports/stage10_ablation_table.csv |
| Benchmark A (Complex-Unseen) | Delta HBonds | Spearman | Stage 10 B9 | 0.0968 | 26 | 12 | 98.68% (1U0C) | [-0.3130, 0.4818] | COMPLEX_UNSEEN_ONLY | reports/stage10_ablation_table.csv |
| Benchmark A (Complex-Unseen) | DNA Major Groove Change | Spearman | Stage 10 B9 | 0.1646 | 26 | 12 | 98.68% (1U0C) | [-0.2559, 0.5506] | COMPLEX_UNSEEN_ONLY | reports/stage10_ablation_table.csv |
| Benchmark A (Complex-Unseen) | Internal Deformation | Spearman | Stage 10 B9 | 0.1738 | 26 | 12 | 98.68% (1U0C) | [-0.2304, 0.5376] | COMPLEX_UNSEEN_ONLY | reports/stage10_ablation_table.csv |
| Benchmark A (Complex-Unseen) | Edge Contact-Loss | AUROC | Stage 10 Hurdle | 0.8808 | 849 | 12 | 98.68% (1U0C) | [0.8565, 0.9036] | COMPLEX_UNSEEN_ONLY | results/structural/stage10_predictions.parquet |
| Benchmark A (Complex-Unseen) | Edge Contact-Loss | Brier Score | Stage 10 Hurdle | 0.0688 | 849 | 12 | 98.68% (1U0C) | [0.0593, 0.0789] | COMPLEX_UNSEEN_ONLY | results/structural/stage10_predictions.parquet |
| Benchmark A (Complex-Unseen) | Edge Contact-Gain | AUROC | Stage 10 Hurdle | 0.6876 | 849 | 12 | 98.68% (1U0C) | [0.6165, 0.7563] | COMPLEX_UNSEEN_ONLY | results/structural/stage10_predictions.parquet |