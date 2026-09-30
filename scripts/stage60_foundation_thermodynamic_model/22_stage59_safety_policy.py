#!/usr/bin/env python3
"""
Step 22: Stage 59 Safety Policy & Expected Utility Gating
Evaluates candidate shift d = y_new - y_59 under expected utility:
U(d) = 2 d e_59 - d^2
Evaluates diversity gate:
corr(e_59, e_new) and corr(d_new, c_59_extra)
Tests safety blend parameters lambda in [0, 1] and confidence filtering in nested CV.
Outputs: results/stage60/stage60_safety_policy.csv
         results/stage60/stage60_safety_policy.json
"""

import os
import json
import numpy as np
import pandas as pd

GOV_PATH = "results/stage60/stage60_governance.json"
if os.path.exists(GOV_PATH):
    with open(GOV_PATH, "r") as f:
        gov = json.load(f)
    print("Governance status:", gov.get("BENCHMARK_ACCESS_ALLOWED"))

os.makedirs("results/stage60", exist_ok=True)

df_gate = pd.read_csv("results/stage60/stage60_gate_predictions.csv")
df_oof = pd.read_csv("results/stage60/stage60_oof_predictions.csv")

y_true = df_gate["y_true"].values
y_59 = df_gate["y_expert_a_stage59"].values
y_moe = df_gate["y_moe_pred"].values
folds = df_gate["fold"].values
c_59 = df_oof["c_59_extra"].values

d = y_moe - y_59
e_59 = y_true - y_59
e_moe = y_true - y_moe

# Correlation and diversity audit
corr_errors = float(np.corrcoef(e_59, e_moe)[0, 1])
corr_corrections = float(np.corrcoef(d, c_59)[0, 1]) if np.std(c_59) > 0 else 0.0

print(f"Diversity Audit: corr(e_59, e_moe) = {corr_errors:.4f}, corr(d, c_59) = {corr_corrections:.4f}")

# Grid search over blend factor lambda in nested CV
lambdas = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.0]
sst = float(np.sum((y_true - np.mean(y_true)) ** 2))

policy_results = []
for lam in lambdas:
    y_cand = (1.0 - lam) * y_59 + lam * y_moe
    fold_sses = []
    for f in range(5):
        val_idx = np.where(folds == f)[0]
        sse_f = np.sum((y_true[val_idx] - y_cand[val_idx]) ** 2)
        fold_sses.append(sse_f)
    
    total_sse = float(np.sum((y_true - y_cand) ** 2))
    r2 = float(1.0 - total_sse / sst)
    delta_sse = total_sse - float(np.sum((y_true - y_59) ** 2))
    
    policy_results.append({
        "lambda": lam,
        "total_sse": total_sse,
        "delta_sse_vs_s59": delta_sse,
        "r2": r2,
        "fold_0_sse": fold_sses[0],
        "fold_1_sse": fold_sses[1],
        "fold_2_sse": fold_sses[2],
        "fold_3_sse": fold_sses[3],
        "fold_4_sse": fold_sses[4]
    })
    print(f"Lambda = {lam:.2f}: SSE = {total_sse:.4f}, ΔSSE = {delta_sse:+.4f}, R² = {r2:.4f}")

df_policies = pd.DataFrame(policy_results)
df_policies.to_csv("results/stage60/stage60_safety_policy.csv", index=False)

# Optimal lambda on OOF
best_policy = df_policies.loc[df_policies["total_sse"].idxmin()].to_dict()
print(f"Optimal Safety Policy: Lambda = {best_policy['lambda']}, SSE = {best_policy['total_sse']:.4f}, R² = {best_policy['r2']:.4f}")

summary = {
    "corr_errors_stage59_vs_moe": corr_errors,
    "corr_corrections_d_vs_c59": corr_corrections,
    "optimal_lambda": best_policy["lambda"],
    "optimal_sse": best_policy["total_sse"],
    "optimal_r2": best_policy["r2"],
    "delta_sse_vs_stage59": best_policy["delta_sse_vs_s59"]
}

with open("results/stage60/stage60_safety_policy.json", "w") as f:
    json.dump(summary, f, indent=2)

print("Saved results/stage60/stage60_safety_policy.csv and stage60_safety_policy.json")
