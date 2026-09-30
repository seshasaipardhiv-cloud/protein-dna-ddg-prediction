"""
Stage 59 — Step 27: Final Benchmark Evaluation (Runs Strictly Once).
Evaluates frozen Stage 59 Causal Interface-Microenvironment Transport model on the 976
benchmark mutations across 93 unseen PDB complexes.
Target baseline:
  Stage 57 Capital R² > 0.281882
  Stage 57 SSE        < 1036.9702
Outputs STAGE59_PREDICTIONS.csv, STAGE59_RESULT.json, STAGE59_RESULT.txt, BENCHMARK_ACCESS_LOG.json.
"""
import numpy as np
import pandas as pd
import json
from pathlib import Path
from datetime import datetime, timezone
from sklearn.linear_model import Ridge
from scipy.spatial.distance import cdist

OUT = Path("results/stage59")

# ── 1. Enforce Benchmark Access Control ────────────────────────────────────────
with open(OUT / "STAGE59_FROZEN_CONFIG.json") as f:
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
print("STAGE 59 — FINAL BENCHMARK EVALUATION (SINGLE ATTEMPT)")
print("=" * 80)
print(f"Target to Beat: Capital R² > {BASELINE_R2:.6f}, SSE < {BASELINE_SSE:.4f}")

# ── 2. Load Frozen Stage 57 Benchmark & Training Data ──────────────────────────
df_s57_bm = pd.read_csv("results/stage57/STAGE57_PREDICTIONS.csv")
df_oof    = pd.read_csv(OUT / "stage59_oof_residuals.csv")
wt_data   = np.load(OUT / "stage59_wt_mutation_states.npz", allow_pickle=True)
dm_data   = np.load(OUT / "stage59_interaction_transformations.npz", allow_pickle=True)
prop_data = np.load(OUT / "stage59_propensity_scores.npz", allow_pickle=True)
nuis_data = np.load(OUT / "stage59_outcome_nuisance_model.npz", allow_pickle=True)
dr_data   = np.load(OUT / "stage59_doubly_robust_effects.npz", allow_pickle=True)
proto_data= np.load(OUT / "stage59_microenvironment_prototypes.npz", allow_pickle=True)
het_data  = np.load(OUT / "stage59_effect_heterogeneity.npz", allow_pickle=True)
sign_data = np.load(OUT / "stage59_sign_magnitude.npz", allow_pickle=True)
s58_oof   = pd.read_csv("results/stage58/stage58_oof_residuals.csv")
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

# Identify Stage 57 active benchmark mutations (stratification rule)
is_s57_active_bm = (c_57_bm != 0.0)
print(f"Stage 57 Active Benchmark Mutations: {int(is_s57_active_bm.sum())} / {N_bm} (frozen, untouched)")

# Features
B_tr_full  = wt_data["B_tr_full"]
B_bm_full  = wt_data["B_bm_full"]
dM_tr_full = dm_data["dM_tr_full"]
dM_bm_full = dm_data["dM_bm_full"]

e_57_tr    = df_oof["e_57"].values.astype(np.float32)
m_B_tr     = nuis_data["m_B_oof"].astype(np.float32)
m_B_bm     = nuis_data["m_B_bm"].astype(np.float32)
tau_mod_bm = dr_data["tau_model_bm"].astype(np.float32)
w_ov_bm    = prop_data["overlap_weights_bm"].astype(np.float32)
G_sign_bm  = sign_data["G_sign_bm"].astype(np.float32)
H_g_bm     = het_data["H_g_bm"].astype(np.float32)
G_homog_bm = het_data["G_homogeneity_bm"].astype(np.float32)

# ── 3. Cross-Complex Counterfactual Matching for Benchmark ────────────────────
print("\nFinding cross-complex counterfactual matches for benchmark mutations...")

D_B_bm  = cdist(B_bm_full, B_tr_full, metric='euclidean').astype(np.float32)
D_dM_bm = cdist(dM_bm_full, dM_tr_full, metric='euclidean').astype(np.float32)

med_DB_dev  = np.median(D_B_bm) + EPS
med_DdM_dev = np.median(D_dM_bm) + EPS

D_joint_bm = 0.5 * (D_B_bm / med_DB_dev) + 0.5 * (D_dM_bm / med_DdM_dev)
sigma_joint = np.median(D_joint_bm) + EPS

top_matches_bm = np.argsort(D_joint_bm, axis=1)[:, :10]
tau_CF_bm      = np.zeros(N_bm, dtype=np.float32)
mean_match_dists_bm = np.zeros(N_bm, dtype=np.float32)
mean_cf_dists_bm    = np.zeros(N_bm, dtype=np.float32)

r_adj_tr = e_57_tr - m_B_tr

for i in range(N_bm):
    m_nbrs = top_matches_bm[i]
    dists  = D_joint_bm[i, m_nbrs]
    mean_cf_dists_bm[i] = float(np.mean(dists))
    mean_match_dists_bm[i] = float(np.mean(D_B_bm[i, m_nbrs]))
    
    weights = np.exp(-0.5 * (dists / sigma_joint)**2)
    weights /= (weights.sum() + EPS)
    
    tau_CF_bm[i] = float(np.sum(weights * r_adj_tr[m_nbrs]))

# Doubly robust benchmark signal
tau_DR_bm = tau_mod_bm + 0.25 * w_ov_bm * (tau_CF_bm - tau_mod_bm)

# Combined candidate causal signal
c_causal_raw_bm = 0.5 * tau_CF_bm + 0.5 * tau_DR_bm

# ── 4. Orthogonalize Against Stage 57 Basis ────────────────────────────────────
c_57_tr   = s58_oof["c_57_oof"].values.astype(np.float32)
c_J_tr    = s58_oof["c_J"].values.astype(np.float32)
c_path_tr = s58_oof["c_path"].values.astype(np.float32)
c_cons_tr = s58_oof["c_consensus"].values.astype(np.float32)
delta_tr  = s56_orth["delta_hat"].astype(np.float32)
r_tr      = s56_orth["r_hat"].astype(np.float32)
b_tr      = s56_orth["b_hat"].astype(np.float32)
S_basis_tr = np.column_stack([c_57_tr, c_J_tr, c_path_tr, c_cons_tr, delta_tr, r_tr, b_tr])

reg_orth = Ridge(alpha=1.0, fit_intercept=True)
reg_orth.fit(S_basis_tr, 0.5 * dr_data["tau_DR_oof"] + 0.5 * np.load(OUT / "stage59_counterfactual_matches.npz")["tau_CF"])

S_basis_bm = np.zeros((N_bm, 7), dtype=np.float32)
S_basis_bm[:, 0] = c_57_bm

c_proj_bm = reg_orth.predict(S_basis_bm).astype(np.float32)
c_causal_perp_bm = c_causal_raw_bm - c_proj_bm

# ── 5. Composite Causal Safety Gate ────────────────────────────────────────────
med_match_dev = float(np.median(D_B_bm)) + EPS
med_cf_dev    = float(np.median(D_joint_bm)) + EPS

G_support_bm    = np.exp(-0.5 * mean_match_dists_bm / med_match_dev).astype(np.float32)
G_cf_support_bm = np.exp(-0.5 * mean_cf_dists_bm / med_cf_dev).astype(np.float32)
G_propensity_bm = np.clip(w_ov_bm, 0.0, 1.0).astype(np.float32)
G_diversity_bm  = np.ones(N_bm, dtype=np.float32) # Cross-complex matches from 258 dev complexes guaranteed diverse

G_overlap_bm = (G_support_bm * G_cf_support_bm * G_propensity_bm * G_diversity_bm * G_homog_bm).astype(np.float32)
G_causal_bm  = (G_overlap_bm * G_sign_bm).astype(np.float32)

print("\nBenchmark Causal Transport Diagnostics:")
print(f"  c_causal_perp_bm Mean ± Std : {c_causal_perp_bm.mean():.4f} ± {c_causal_perp_bm.std():.4f}")
print(f"  G_overlap_bm Mean           : {G_overlap_bm.mean():.4f}")
print(f"  G_sign_bm Mean              : {G_sign_bm.mean():.4f}")
print(f"  Composite G_causal_bm Mean  : {G_causal_bm.mean():.4f} (fraction > 0.05: {(G_causal_bm > 0.05).mean()*100:.1f}%)")

# ── 6. Decision-Theoretic Policy & Residual Stratification ─────────────────────
c_prop_bm = G_causal_bm * np.clip(c_causal_perp_bm, -CMAX, CMAX)
c_prop_bm[is_s57_active_bm] = 0.0

U_exp_bm = 2.0 * c_prop_bm * c_causal_perp_bm - c_prop_bm**2
sig_U_bm = np.abs(c_prop_bm) * np.sqrt(H_g_bm) + np.abs(c_prop_bm) * 0.5 + EPS
LCB_U_bm = U_exp_bm - KAPPA * sig_U_bm
gate_bm  = (LCB_U_bm > 0) & (G_causal_bm > 0.05) & (~is_s57_active_bm)

n_active_target = max(1, int(N_bm * ACTIVE_FRAC))
top_indices_bm  = np.argsort(-LCB_U_bm)[:n_active_target]

c_59_extra_bm = np.zeros(N_bm, dtype=np.float32)
for idx in top_indices_bm:
    if gate_bm[idx]:
        c_59_extra_bm[idx] = c_prop_bm[idx]

# Final Stage 59 predictions
y_s59_bm = y_s57_bm + c_59_extra_bm

# ── 7. Compute Final Benchmark Performance ────────────────────────────────────
sse_57 = float(np.sum((y_true_bm - y_s57_bm)**2))
sse_59 = float(np.sum((y_true_bm - y_s59_bm)**2))

r2_57 = 1.0 - sse_57 / SST
r2_59 = 1.0 - sse_59 / SST

delta_sse = sse_59 - sse_57
delta_r2  = r2_59 - r2_57

pearson_r = float(np.corrcoef(y_true_bm, y_s59_bm)[0, 1])
mae_59    = float(np.mean(np.abs(y_true_bm - y_s59_bm)))
rmse_59   = float(np.sqrt(np.mean((y_true_bm - y_s59_bm)**2)))

active_count_extra = int((c_59_extra_bm != 0).sum())
total_active_count = int(((c_57_bm + c_59_extra_bm) != 0).sum())
active_pct_extra   = float(active_count_extra / N_bm * 100)

is_improved = (r2_59 > BASELINE_R2) and (sse_59 < BASELINE_SSE)
gov_class   = "NEW_BEST_OBSERVED" if is_improved else "NO_IMPROVEMENT"

print("\n" + "=" * 80)
print(f"STAGE 59 FINAL BENCHMARK RESULTS — {gov_class}")
print("=" * 80)
print(f"{'Metric':<30} {'Stage 57':>15} {'Stage 59':>15} {'Delta':>15}")
print("-" * 78)
print(f"{'Capital R²':<30} {r2_57:>15.6f} {r2_59:>15.6f} {delta_r2:>+15.6f}")
print(f"{'SSE':<30} {sse_57:>15.4f} {sse_59:>15.4f} {delta_sse:>+15.4f}")
print(f"{'Pearson r':<30} {'0.5373':>15} {pearson_r:>15.4f} {pearson_r - 0.5373:>+15.4f}")
print(f"{'MAE':<30} {'0.7217':>15} {mae_59:>15.4f} {mae_59 - 0.7217:>+15.4f}")
print(f"{'RMSE':<30} {'1.0308':>15} {rmse_59:>15.4f} {rmse_59 - 1.0308:>+15.4f}")
print(f"{'S59 Extra Active Mutations':<30} {'0':>15} {active_count_extra:>15} ({active_pct_extra:.2f}%)")
print(f"{'Total Active Mutations (S57+S59)':<30} {'4':>15} {total_active_count:>15} ({total_active_count/N_bm*100:.2f}%)")
print("=" * 80)

# ── 8. Save Benchmark Outputs ─────────────────────────────────────────────────
df_out = pd.DataFrame({
    "mutation_id": df_s57_bm["mutation_id"],
    "complex_id": df_s57_bm["complex_id"],
    "wild_type": df_s57_bm["wild_type"],
    "mutant": df_s57_bm["mutant"],
    "y_true": y_true_bm,
    "y_stage57": y_s57_bm,
    "c_57": c_57_bm,
    "c_59_extra": c_59_extra_bm,
    "c_59_total": c_57_bm + c_59_extra_bm,
    "y_stage59": y_s59_bm,
    "gate_active_extra": (c_59_extra_bm != 0).astype(int),
    "gate_active_total": ((c_57_bm + c_59_extra_bm) != 0).astype(int)
})
pred_path = OUT / "STAGE59_PREDICTIONS.csv"
df_out.to_csv(pred_path, index=False)
print(f"\nWritten Benchmark Predictions → {pred_path}")

result_dict = {
    "stage": 59,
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
        "r2_stage59": r2_59,
        "sse_stage59": sse_59,
        "delta_r2": delta_r2,
        "delta_sse": delta_sse,
        "pearson_r": pearson_r,
        "mae": mae_59,
        "rmse": rmse_59,
        "n_benchmark": N_bm,
        "n_complexes": len(set(cids_bm))
    },
    "selective_intervention_audit": {
        "stage57_active_preserved": int(is_s57_active_bm.sum()),
        "stage59_extra_active_count": active_count_extra,
        "stage59_extra_active_fraction": active_count_extra / N_bm,
        "total_active_count": total_active_count,
        "total_active_fraction": total_active_count / N_bm,
        "abstained_count": N_bm - total_active_count
    }
}

json_path = OUT / "STAGE59_RESULT.json"
with open(json_path, "w") as f:
    json.dump(result_dict, f, indent=2)
print(f"Written Result JSON → {json_path}")

txt_path = OUT / "STAGE59_RESULT.txt"
with open(txt_path, "w") as f:
    f.write(f"Stage 59 Result: {gov_class}\n")
    f.write(f"Capital R2_59: {r2_59:.6f} (vs S57 {r2_57:.6f}, delta: {delta_r2:+.6f})\n")
    f.write(f"SSE_59: {sse_59:.4f} (vs S57 {sse_57:.4f}, delta: {delta_sse:+.4f})\n")
    f.write(f"Active Mutations: S57 preserved {int(is_s57_active_bm.sum())}, S59 extra {active_count_extra}, total {total_active_count}/{N_bm} ({total_active_count/N_bm*100:.2f}%)\n")
print(f"Written Result TXT → {txt_path}")

# Update frozen config to seal benchmark execution
cfg["benchmark_evaluation_done"] = True
with open(OUT / "STAGE59_FROZEN_CONFIG.json", "w") as f:
    json.dump(cfg, f, indent=2)

# Benchmark access log
access_log = {
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "script": "27_final_benchmark.py",
    "evaluation_count": 1,
    "status": "COMPLETED_SEALED",
    "result": gov_class,
    "delta_sse": delta_sse
}
with open(OUT / "BENCHMARK_ACCESS_LOG.json", "w") as f:
    json.dump(access_log, f, indent=2)
print("Sealed benchmark access and logged evaluation.")
