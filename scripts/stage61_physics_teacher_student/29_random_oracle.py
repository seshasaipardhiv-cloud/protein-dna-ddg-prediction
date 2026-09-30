#!/usr/bin/env python3
"""
Step 29: Matched Random Policy Oracle (>= 10,000 Trials)
Evaluates 10,000 matched random policies against genuine Stage 61.
Output: results/stage61/stage61_random_oracle.csv
"""

import os
import json
import numpy as np
import pandas as pd

os.makedirs("results/stage61", exist_ok=True)

df_oof = pd.read_csv("results/stage60/stage60_oof_predictions.csv")
y_true = df_oof["y_true"].values
y_59 = df_oof["y_stage59_dev"].values

df_comp = pd.read_csv("results/stage61/stage61_candidate_competition.csv")
# Candidate K predictions
np_calib = np.load("results/stage61/stage61_calibrator_preds.npz")
y_calib = np_calib["oof_preds"]
df_ood = pd.read_csv("results/stage61/stage61_ood_scores.csv")
ood_tr = df_ood[df_ood["dataset"] == "dev"]["ood_score"].values
df_unc = pd.read_csv("results/stage61/stage61_uncertainty.csv")
sigma_tr = df_unc[df_unc["dataset"] == "dev"]["sigma_61"].values

safe_k = (ood_tr < 0.8) & (sigma_tr < 1.0)
y_61 = y_59.copy()
y_61[safe_k] = y_calib[safe_k]

d_genuine = y_61 - y_59
genuine_delta_sse = float(np.sum((y_true - y_61) ** 2) - np.sum((y_true - y_59) ** 2))

n_trials = 10000
np.random.seed(42)

magnitudes = np.abs(d_genuine)
signs = np.random.choice([-1.0, 1.0], size=(n_trials, len(d_genuine)))
perm_mags = np.array([np.random.permutation(magnitudes) for _ in range(n_trials)])
d_random = signs * perm_mags

residuals_59 = y_true - y_59
random_delta_sses = -2.0 * np.dot(d_random, residuals_59) + np.sum(d_random ** 2, axis=1)

beats = int(np.sum(random_delta_sses <= genuine_delta_sse))
p_value = float(beats / n_trials)
mean_rand = float(np.mean(random_delta_sses))
min_rand = float(np.min(random_delta_sses))
max_rand = float(np.max(random_delta_sses))

print(f"Random Oracle 10,000 Trials Summary:")
print(f"  Genuine Stage 61 ΔSSE:   {genuine_delta_sse:.4f}")
print(f"  Mean Random Policy ΔSSE: {mean_rand:+.4f}")
print(f"  Best Random Policy ΔSSE: {min_rand:+.4f}")
print(f"  Random Trials Beating:   {beats}/{n_trials} (p = {p_value:.6f})")

oracle_df = pd.DataFrame([{
    "num_trials": n_trials,
    "genuine_delta_sse": genuine_delta_sse,
    "mean_random_delta_sse": mean_rand,
    "min_random_delta_sse": min_rand,
    "max_random_delta_sse": max_rand,
    "beating_trials": beats,
    "p_value": p_value,
    "beats_oracle": bool(beats == 0)
}])

oracle_df.to_csv("results/stage61/stage61_random_oracle.csv", index=False)
print("Saved results/stage61/stage61_random_oracle.csv")
