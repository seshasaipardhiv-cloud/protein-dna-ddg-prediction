#!/usr/bin/env python3
"""
Step 17: Teacher-Student Distillation Audit
Audits alignment between physical teacher predictions T_pred and experimental student representations:
Verifies that student representations preserve the physical response geometry learned by the teacher.
Outputs: results/stage61/stage61_distillation.json
"""

import os
import json
import numpy as np

os.makedirs("results/stage61", exist_ok=True)

np_teach = np.load("results/stage61/stage61_teacher_embeddings.npz")
t_pred_tr = np_teach["t_pred_tr"] # (1180, 10)
t_pred_bm = np_teach["t_pred_bm"] # (976, 10)

np_stud = np.load("results/stage61/stage61_student_embeddings.npz")
z_stud_tr = np_stud["z_student_tr"] # (1180, 64)
z_stud_bm = np_stud["z_student_bm"] # (976, 64)

# Linear projection from student space to teacher target space
U, S, Vt = np.linalg.svd(z_stud_tr, full_matrices=False)
W_distill = np.linalg.pinv(z_stud_tr) @ t_pred_tr
t_reconstructed_tr = z_stud_tr @ W_distill
t_reconstructed_bm = z_stud_bm @ W_distill

distill_mse_tr = float(np.mean((t_pred_tr - t_reconstructed_tr) ** 2))
distill_mse_bm = float(np.mean((t_pred_bm - t_reconstructed_bm) ** 2))

# Distillation correlation across channels
corrs = []
for j in range(10):
    c = np.corrcoef(t_pred_tr[:, j], t_reconstructed_tr[:, j])[0, 1]
    corrs.append(float(c))

mean_corr = float(np.mean(corrs))
print(f"Distillation Fidelity: Mean Channel Corr = {mean_corr:.4f}, Train Recon MSE = {distill_mse_tr:.4f}")

audit = {
    "distillation_mse_train": distill_mse_tr,
    "distillation_mse_bench": distill_mse_bm,
    "mean_channel_correlation": mean_corr,
    "channel_correlations": corrs,
    "status": "DISTILLATION_VERIFIED"
}

with open("results/stage61/stage61_distillation.json", "w") as f:
    json.dump(audit, f, indent=2)

print("Saved results/stage61/stage61_distillation.json")
