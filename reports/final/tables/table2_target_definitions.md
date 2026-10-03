# Table 2: Biophysical Target Definitions

| Target Name | Mathematical Definition | Distance / Geometric Threshold | Sign / Units | Evaluation Metric |
| --- | --- | --- | --- | --- |
| Delta Contacts (ΔC) | C_WT - C_MUT | Heavy-atom distance <= 4.5 A | Count (negative = contacts lost) | Spearman rs, RMSE, MAE |
| Delta HBonds (ΔH) | H_WT - H_MUT | Donor-acceptor <= 3.5 A, angle >= 120 deg | Count (negative = bonds lost) | Spearman rs, RMSE, MAE |
| Edge Contact-Loss | I(d_WT <= 4.5 A and d_MUT > 4.5 A) | Interface edge within 8.0 A in WT | Binary (1 = contact lost) | AUROC, Brier calibration score |
| Edge Contact-Gain | I(d_WT > 4.5 A and d_MUT <= 4.5 A) | Interface edge within 8.0 A in WT | Binary (1 = contact gained) | AUROC |
| Internal Deformation (δ_int) | ||x_MUT,aligned - x_WT|| | Backbone Cα atoms after Kabsch superposition | Displacement in Angstroms (A) | Spearman rs, RMSE, MAE |
| DNA Major Groove Change (Δw) | w_MUT - w_WT | Sugar-phosphate backbone atoms at mutation step | Width delta in Angstroms (A) | Spearman rs, RMSE, MAE |
| Local Perturbation Field (Δd_ij) | d_ij^MUT - d_ij^WT | Atom pairs binned into 5 shells (0-4A to >16A) | Signed & magnitude delta in A | Shell-stratified MAE & rs |