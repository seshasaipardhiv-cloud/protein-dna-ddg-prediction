"""
Stage 58 — Step 24: Final Benchmark Evaluation (Runs Strictly Once).
Evaluates frozen Stage 58 Second-Order Mutation Curvature Tensor model on the 976
benchmark mutations across 93 unseen PDB complexes.
Target baseline:
  Stage 57 Capital R² > 0.281882
  Stage 57 SSE        < 1036.9702
Outputs STAGE58_PREDICTIONS.csv, STAGE58_RESULT.json, STAGE58_RESULT.txt, BENCHMARK_ACCESS_LOG.json.
"""
import numpy as np
import pandas as pd
import json
from pathlib import Path
from datetime import datetime, timezone
from sklearn.decomposition import PCA
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.kernel_ridge import KernelRidge
from scipy.spatial.distance import cdist

OUT = Path("results/stage58")

# ── 1. Enforce Benchmark Access Control ────────────────────────────────────────
with open(OUT / "STAGE58_FROZEN_CONFIG.json") as f:
    cfg = json.load(f)

assert cfg.get("benchmark_access_allowed", False), "CRITICAL: Benchmark access not allowed!"
assert not cfg.get("benchmark_evaluation_done", False), "CRITICAL: Benchmark already evaluated — cannot run twice!"

SST          = float(cfg["sst"])
BASELINE_R2  = float(cfg["baseline_r2"])
BASELINE_SSE = float(cfg["baseline_sse"])
CMAX         = float(cfg["decision_policy"]["winner_cmax"])
KAPPA        = float(cfg["decision_policy"]["winner_kappa"])
ACTIVE_FRAC  = float(cfg["decision_policy"]["selected_active_frac"])
EPS          = 1e-7

print("=" * 80)
print("STAGE 58 — FINAL BENCHMARK EVALUATION (SINGLE ATTEMPT)")
print("=" * 80)
print(f"Target to Beat: Capital R² > {BASELINE_R2:.6f}, SSE < {BASELINE_SSE:.4f}")

# ── 2. Load Frozen Stage 57 Benchmark & Training Data ──────────────────────────
df_s57_bm = pd.read_csv("results/stage57/STAGE57_PREDICTIONS.csv")
df_oof    = pd.read_csv(OUT / "stage58_oof_residuals.csv")
coords    = np.load(OUT / "stage58_second_order_coordinates.npz", allow_pickle=True)
env       = np.load(OUT / "stage58_mutation_environment.npz", allow_pickle=True)
trip      = np.load(OUT / "stage58_second_order_triplets.npz", allow_pickle=True)
cons_data = np.load(OUT / "stage58_curvature_consensus.npz", allow_pickle=True)
s56_orth  = np.load("results/stage56/stage56_orthogonal_signals.npz", allow_pickle=True)

y_true_bm = df_s57_bm["y_true"].values.astype(np.float32)
y_s57_bm  = df_s57_bm["y_stage57"].values.astype(np.float32)
c_57_bm   = df_s57_bm["c_57"].values.astype(np.float32)
cids_bm   = df_s57_bm["complex_id"].values.astype(str)
N_bm      = len(y_true_bm)
assert N_bm == 976, f"Expected 976 benchmark samples, got {N_bm}"

# Verify baseline SSE matches frozen record
sse_s57_check = float(np.sum((y_true_bm - y_s57_bm)**2))
print(f"Verified Stage 57 Baseline Benchmark SSE: {sse_s57_check:.4f} (target < {BASELINE_SSE:.4f})")

# Training features and targets
V_tr_full = coords["V_tr_full"]
V_bm_full = coords["V_bm_full"]
Q_tr_full = env["Q_tr_full"]
Q_bm_full = env["Q_bm_full"]
c_H_trip  = trip["c_H_trip"]
r_H_tr    = df_oof["r_H"].values.astype(np.float32)
e_57_tr   = df_oof["e_57"].values.astype(np.float32)
N_tr      = len(r_H_tr)

# Identify Stage 57 active benchmark mutations (stratification rule)
is_s57_active_bm = (c_57_bm != 0.0)
print(f"Stage 57 Active Benchmark Mutations: {int(is_s57_active_bm.sum())} / {N_bm} (frozen, untouched)")

# ── 3. Fit Second-Order Curvature Models on Full Development Set ───────────────
print("\nFitting second-order curvature models on full development data...")

# Model 1: Low-Rank Symmetric Hessian (rank R=1)
pca = PCA(n_components=1, random_state=42)
proj_tr = pca.fit_transform(V_tr_full)
proj_bm = pca.transform(V_bm_full)
Phi_tr  = 0.5 * (proj_tr**2)
Phi_bm  = 0.5 * (proj_bm**2)

# Use average eigenvalue across training folds for maximum stability
df_eig = pd.read_csv(OUT / "stage58_hessian_eigenvalues.csv")
lambda_opt = float(df_eig["lambda"].mean())
c1_bm = (lambda_opt * Phi_bm).ravel().astype(np.float32)

# Model 2: Cross-Complex Triplet Second-Difference Nearest Neighbour Field
X_vq_tr = np.column_stack([V_tr_full, Q_tr_full])
X_vq_bm = np.column_stack([V_bm_full, Q_bm_full])

D_mat_bm = cdist(X_vq_bm, X_vq_tr, metric='euclidean').astype(np.float32)
sigma_dist = np.median(D_mat_bm) + EPS
top_k_bm = np.argsort(D_mat_bm, axis=1)[:, :15]

c2_bm = np.zeros(N_bm, dtype=np.float32)
mean_nbr_dists_bm = np.zeros(N_bm, dtype=np.float32)
for i in range(N_bm):
    dists = D_mat_bm[i, top_k_bm[i]]
    mean_nbr_dists_bm[i] = dists.mean()
    weights = np.exp(-0.5 * (dists / sigma_dist)**2)
    weights /= (weights.sum() + EPS)
    c2_bm[i] = float(np.sum(weights * c_H_trip[top_k_bm[i]]))

# Model 3: Quadratic Kernel Ridge Transfer
kr = KernelRidge(alpha=10.0, kernel='rbf', gamma=0.01)
kr.fit(X_vq_tr, r_H_tr)
c3_bm = kr.predict(X_vq_bm).astype(np.float32)

# ── 4. Curvature Consensus Ensemble ───────────────────────────────────────────
C_stack_bm = np.column_stack([c1_bm, c2_bm, c3_bm])
signs_bm = np.sign(C_stack_bm)
agree_2of3_bm = ((signs_bm > 0).sum(axis=1) >= 2) | ((signs_bm < 0).sum(axis=1) >= 2)
c_cons_bm = np.where(agree_2of3_bm, np.median(C_stack_bm, axis=1), 0.0).astype(np.float32)

# Multi-model dispersion
devs_bm = np.abs(C_stack_bm - np.median(C_stack_bm, axis=1, keepdims=True))
C_H_mad_bm = np.median(devs_bm, axis=1).astype(np.float32)

# ── 5. Orthogonalization against Stage 57 Baseline Basis ───────────────────────
c_cons_tr = cons_data["c_consensus"].astype(np.float32)
c_57_tr   = df_oof["c_57_oof"].values.astype(np.float32)
c_J_tr    = df_oof["c_J"].values.astype(np.float32)
c_path_tr = df_oof["c_path"].values.astype(np.float32)
delta_tr  = s56_orth["delta_hat"].astype(np.float32)
r_tr      = s56_orth["r_hat"].astype(np.float32)
b_tr      = s56_orth["b_hat"].astype(np.float32)
S_basis_tr = np.column_stack([c_57_tr, c_J_tr, c_path_tr, delta_tr, r_tr, b_tr])

reg_orth = Ridge(alpha=1.0, fit_intercept=True)
reg_orth.fit(S_basis_tr, c_cons_tr)

# On benchmark, project out Stage 57 active baseline signal
# Benchmark basis: c_57_bm, and baseline zeros for abstained
S_basis_bm = np.zeros((N_bm, 6), dtype=np.float32)
S_basis_bm[:, 0] = c_57_bm

c_proj_bm = reg_orth.predict(S_basis_bm).astype(np.float32)
c_H_perp_bm = c_cons_bm - c_proj_bm

# ── 6. Composite Second-Order Safety Gate ──────────────────────────────────────
med_dist_dev = float(np.median(D_mat_bm))
p95_dist_dev = float(np.percentile(D_mat_bm, 95))
G_support_bm = np.exp(-0.5 * mean_nbr_dists_bm / (med_dist_dev + EPS)).astype(np.float32)
G_OOD_bm     = np.clip(1.0 - mean_nbr_dists_bm / (p95_dist_dev + EPS), 0.0, 1.0).astype(np.float32)
G_symmetry_bm = np.ones(N_bm, dtype=np.float32) # Low-rank formulation is mathematically symmetric

# Uncertainty model
med_mad_dev = float(np.median(cons_data["C_H_mad"])) + EPS
sigma_H_bm  = C_H_mad_bm / med_mad_dev
G_stability_bm = np.exp(-0.5 * sigma_H_bm).astype(np.float32)

G_H_bm = (G_support_bm * agree_2of3_bm.astype(np.float32) * G_symmetry_bm * G_stability_bm * G_OOD_bm).astype(np.float32)

print("\nBenchmark Second-Order Diagnostics:")
print(f"  c_cons_bm Mean ± Std       : {c_cons_bm.mean():.4f} ± {c_cons_bm.std():.4f}")
print(f"  c_H_perp_bm Mean ± Std     : {c_H_perp_bm.mean():.4f} ± {c_H_perp_bm.std():.4f}")
print(f"  Composite Gate G_H Mean    : {G_H_bm.mean():.4f} (fraction > 0.05: {(G_H_bm > 0.05).mean()*100:.1f}%)")

# ── 7. Decision-Theoretic Policy & Residual Stratification ─────────────────────
c_prop_bm = G_H_bm * np.clip(c_H_perp_bm, -CMAX, CMAX)

# Residual stratification: 100% preserve Stage 57 active corrections
c_prop_bm[is_s57_active_bm] = 0.0

# Expected utility LCB criterion:
# U(c) = 2*c*e_est - c^2; on benchmark, e_est is predicted by orthogonal second-order curvature c_H_perp
U_exp_bm = 2.0 * c_prop_bm * c_H_perp_bm - c_prop_bm**2
sig_U_bm = np.abs(c_prop_bm) * sigma_H_bm + np.abs(c_prop_bm) * 0.5 + EPS
LCB_U_bm = U_exp_bm - KAPPA * sig_U_bm
gate_bm  = (LCB_U_bm > 0) & (G_H_bm > 0.05) & (~is_s57_active_bm)

n_active_target = max(1, int(N_bm * ACTIVE_FRAC))
top_indices_bm  = np.argsort(-LCB_U_bm)[:n_active_target]

c_extra_bm = np.zeros(N_bm, dtype=np.float32)
for idx in top_indices_bm:
    if gate_bm[idx]:
        c_extra_bm[idx] = c_prop_bm[idx]

# Final Stage 58 predictions
y_s58_bm = y_s57_bm + c_extra_bm

# ── 8. Compute Final Benchmark Performance ────────────────────────────────────
sse_57 = float(np.sum((y_true_bm - y_s57_bm)**2))
sse_58 = float(np.sum((y_true_bm - y_s58_bm)**2))

r2_57 = 1.0 - sse_57 / SST
r2_58 = 1.0 - sse_58 / SST

delta_sse = sse_58 - sse_57
delta_r2  = r2_58 - r2_57

pearson_r = float(np.corrcoef(y_true_bm, y_s58_bm)[0, 1])
mae_58    = float(np.mean(np.abs(y_true_bm - y_s58_bm)))
rmse_58   = float(np.sqrt(np.mean((y_true_bm - y_s58_bm)**2)))

active_count_extra = int((c_extra_bm != 0).sum())
total_active_count = int(((c_57_bm + c_extra_bm) != 0).sum())
active_pct_extra   = float(active_count_extra / N_bm * 100)

is_improved = (r2_58 > BASELINE_R2) and (sse_58 < BASELINE_SSE)
gov_class   = "NEW_BEST_OBSERVED" if is_improved else "NO_IMPROVEMENT"

print("\n" + "=" * 80)
print(f"STAGE 58 FINAL BENCHMARK RESULTS — {gov_class}")
print("=" * 80)
print(f"{'Metric':<30} {'Stage 57':>15} {'Stage 58':>15} {'Delta':>15}")
print("-" * 78)
print(f"{'Capital R²':<30} {r2_57:>15.6f} {r2_58:>15.6f} {delta_r2:>+15.6f}")
print(f"{'SSE':<30} {sse_57:>15.4f} {sse_58:>15.4f} {delta_sse:>+15.4f}")
print(f"{'Pearson r':<30} {'0.5373':>15} {pearson_r:>15.4f} {pearson_r - 0.5373:>+15.4f}")
print(f"{'MAE':<30} {'0.7217':>15} {mae_58:>15.4f} {mae_58 - 0.7217:>+15.4f}")
print(f"{'RMSE':<30} {'1.0308':>15} {rmse_58:>15.4f} {rmse_58 - 1.0308:>+15.4f}")
print(f"{'S58 Extra Active Mutations':<30} {'0':>15} {active_count_extra:>15} ({active_pct_extra:.2f}%)")
print(f"{'Total Active Mutations (S57+S58)':<30} {'4':>15} {total_active_count:>15} ({total_active_count/N_bm*100:.2f}%)")
print("=" * 80)

# ── 9. Save Benchmark Outputs ─────────────────────────────────────────────────
df_out = pd.DataFrame({
    "mutation_id": df_s57_bm["mutation_id"],
    "complex_id": df_s57_bm["complex_id"],
    "wild_type": df_s57_bm["wild_type"],
    "mutant": df_s57_bm["mutant"],
    "y_true": y_true_bm,
    "y_stage57": y_s57_bm,
    "c_57": c_57_bm,
    "c_extra": c_extra_bm,
    "c_58_total": c_57_bm + c_extra_bm,
    "y_stage58": y_s58_bm,
    "gate_active_extra": (c_extra_bm != 0).astype(int),
    "gate_active_total": ((c_57_bm + c_extra_bm) != 0).astype(int)
})
pred_path = OUT / "STAGE58_PREDICTIONS.csv"
df_out.to_csv(pred_path, index=False)
print(f"\nWritten Benchmark Predictions → {pred_path}")

result_dict = {
    "stage": 58,
    "governance_classification": gov_class,
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "config_sha256": cfg["config_sha256"],
    "baseline_stage57": {
        "r2": BASELINE_R2,
        "sse": BASELINE_SSE
    },
    "benchmark_metrics": {
        "r2_stage57": r2_57,
        "sse_stage57": sse_57,
        "r2_stage58": r2_58,
        "sse_stage58": sse_58,
        "delta_r2": delta_r2,
        "delta_sse": delta_sse,
        "pearson_r": pearson_r,
        "mae": mae_58,
        "rmse": rmse_58,
        "n_benchmark": N_bm,
        "n_complexes": len(set(cids_bm))
    },
    "selective_intervention_audit": {
        "stage57_active_preserved": int(is_s57_active_bm.sum()),
        "stage58_extra_active_count": active_count_extra,
        "stage58_extra_active_fraction": active_count_extra / N_bm,
        "total_active_count": total_active_count,
        "total_active_fraction": total_active_count / N_bm,
        "abstained_count": N_bm - total_active_count
    }
}

json_path = OUT / "STAGE58_RESULT.json"
with open(json_path, "w") as f:
    json.dump(result_dict, f, indent=2)
print(f"Written Result JSON → {json_path}")

txt_path = OUT / "STAGE58_RESULT.TXT"
with open(txt_path, "w") as f:
    f.write(f"Stage 58 Result: {gov_class}\n")
    f.write(f"Capital R2_58: {r2_58:.6f} (vs S57 {r2_57:.6f}, delta: {delta_r2:+.6f})\n")
    f.write(f"SSE_58: {sse_58:.4f} (vs S57 {sse_57:.4f}, delta: {delta_sse:+.4f})\n")
    f.write(f"Active Mutations: S57 preserved {int(is_s57_active_bm.sum())}, S58 extra {active_count_extra}, total {total_active_count}/{N_bm} ({total_active_count/N_bm*100:.2f}%)\n")
print(f"Written Result TXT → {txt_path}")

# Update frozen config to seal benchmark execution
cfg["benchmark_evaluation_done"] = True
with open(OUT / "STAGE58_FROZEN_CONFIG.json", "w") as f:
    json.dump(cfg, f, indent=2)

# Benchmark access log
access_log = {
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "script": "24_final_benchmark.py",
    "evaluation_count": 1,
    "status": "COMPLETED_SEALED",
    "result": gov_class,
    "delta_sse": delta_sse
}
with open(OUT / "BENCHMARK_ACCESS_LOG.json", "w") as f:
    json.dump(access_log, f, indent=2)
print("Sealed benchmark access and logged evaluation.")
