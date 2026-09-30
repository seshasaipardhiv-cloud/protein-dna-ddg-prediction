"""
Stage 57 — Step 24: Final Benchmark Evaluation (Runs Strictly Once).
Evaluates frozen Stage 57 Counterfactual Mutation Vector Field model on the 976
benchmark mutations across 93 unseen PDB complexes.
Success criteria:
  Capital R²_57 > 0.281778
  SSE_57       < 1037.1217
Outputs STAGE57_PREDICTIONS.csv, STAGE57_RESULT.json, STAGE57_RESULT.txt.
"""
import numpy as np
import pandas as pd
import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone
from sklearn.linear_model import HuberRegressor
from scipy.spatial.distance import cdist

OUT = Path("results/stage57")

# ── 1. Enforce Benchmark Access Control ────────────────────────────────────────
with open(OUT / "STAGE57_FROZEN_CONFIG.json") as f:
    cfg = json.load(f)

assert cfg.get("benchmark_access_allowed", False), "CRITICAL: Benchmark access not allowed!"
assert not cfg.get("benchmark_evaluation_done", False), "CRITICAL: Benchmark already evaluated — cannot run twice!"

SST          = float(cfg["sst"])
BASELINE_R2  = float(cfg["baseline_r2"])
BASELINE_SSE = float(cfg["baseline_sse"])
CMAX         = float(cfg["decision_policy"]["winner_cmax"])
ALPHA        = float(cfg["decision_policy"]["winner_alpha"])
KAPPA        = float(cfg["decision_policy"]["winner_kappa"])
ACTIVE_FRAC  = float(cfg["decision_policy"]["selected_active_frac"])
EPS          = 1e-7

print("=" * 80)
print("STAGE 57 — FINAL BENCHMARK EVALUATION (SINGLE ATTEMPT)")
print("=" * 80)
print(f"Target to Beat: R² > {BASELINE_R2:.6f}, SSE < {BASELINE_SSE:.4f}")

# ── 2. Load Development & Benchmark Data ───────────────────────────────────────
df_bm   = pd.read_csv("results/stage56/STAGE56_PREDICTIONS.csv")
df_oof  = pd.read_csv(OUT / "stage57_oof_aligned.csv")
coords  = np.load(OUT / "stage57_transformation_coordinates.npz", allow_pickle=True)
vecs    = np.load(OUT / "stage57_mutation_vectors.npz", allow_pickle=True)
df_pda_tr = pd.read_parquet("results/stage42/pda_features_train_clean.parquet")
df_pda_bm = pd.read_parquet("results/stage42/pda_features_bench.parquet")

y_true_bm = df_bm["y_true"].values.astype(np.float32)
y_s56_bm  = df_bm["y_stage56"].values.astype(np.float32)
cids_bm   = df_bm["complex_id"].values.astype(str)
N_bm      = len(y_true_bm)
assert N_bm == 976, f"Expected 976 benchmark samples, got {N_bm}"

e_56_tr = df_oof["e_56"].values.astype(np.float32)
N_tr    = len(e_56_tr)

# Development features for nearest neighbour search
V_all_tr = vecs["V_all_tr_full"]
V_all_bm = vecs["V_all_bm_full"]
V_hat_tr = vecs["V_all_tr_hat_full"]
V_hat_bm = vecs["V_all_bm_hat_full"]
mag_tr   = vecs["mag_all_tr_full"]
mag_bm   = vecs["mag_all_bm_full"]

Env_tr = coords["Env_tr"]
Env_bm = coords["Env_bm"]

mech_cols   = ['delta_elec_energy', 'delta_vdw_energy', 'delta_hb_sidechain', 'polar_contacts', 'nonpolar_contacts']
struct_cols = ['rsa_complex', 'interface_exclusion', 'contact_density', 'rin_degree', 'ss_sheet', 'ss_helix']
Mech_tr   = df_pda_tr[mech_cols].values.astype(np.float32)
Mech_bm   = df_pda_bm[mech_cols].values.astype(np.float32)
Struct_tr = df_pda_tr[struct_cols].values.astype(np.float32)
Struct_bm = df_pda_bm[struct_cols].values.astype(np.float32)

# ── 3. Find Cross-Complex Development Neighbours for Benchmark Mutations ───────
print("Finding nearest development neighbours for benchmark mutations...")

# Compute distances from benchmark to all development samples
cos_sim = np.clip(np.dot(V_hat_bm, V_hat_tr.T), -1.0, 1.0)
D_trans = (1.0 - cos_sim) + 0.5 * (np.abs(mag_bm[:, None] - mag_tr[None, :]) / (mag_bm[:, None] + mag_tr[None, :] + EPS))

mu_env, std_env = Env_tr.mean(axis=0), Env_tr.std(axis=0) + EPS
mu_mech, std_mech = Mech_tr.mean(axis=0), Mech_tr.std(axis=0) + EPS
mu_str, std_str = Struct_tr.mean(axis=0), Struct_tr.std(axis=0) + EPS

D_env   = cdist((Env_bm - mu_env)/std_env, (Env_tr - mu_env)/std_env, metric='euclidean').astype(np.float32)
D_mech  = cdist((Mech_bm - mu_mech)/std_mech, (Mech_tr - mu_mech)/std_mech, metric='euclidean').astype(np.float32)
D_struct = cdist((Struct_bm - mu_str)/std_str, (Struct_tr - mu_str)/std_str, metric='euclidean').astype(np.float32)

D_trans /= (np.median(D_trans) + EPS)
D_env   /= (np.median(D_env) + EPS)
D_mech  /= (np.median(D_mech) + EPS)
D_struct /= (np.median(D_struct) + EPS)

# Use winning distance weights (0.40, 0.25, 0.20, 0.15)
w = (0.40, 0.25, 0.20, 0.15)
D_comb_bm = w[0]*D_trans + w[1]*D_env + w[2]*D_mech + w[3]*D_struct

K = 20
top_k_bm = np.argsort(D_comb_bm, axis=1)[:, :K]

# ── 4. Compute Benchmark Path Transport, Curvature, and Curl ──────────────────
print("Computing path-integrated transport across benchmark mutations...")

T_POINTS = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float32)
SIMPSON_W = np.array([1.0/12.0, 4.0/12.0, 2.0/12.0, 4.0/12.0, 1.0/12.0], dtype=np.float32)

path_derivs_bm = np.zeros((N_bm, len(T_POINTS)), dtype=np.float32)
c_path_bm      = np.zeros(N_bm, dtype=np.float32)
mean_nbr_dists = np.zeros(N_bm, dtype=np.float32)

for i in range(N_bm):
    nbrs = top_k_bm[i]
    dists = D_comb_bm[i, nbrs]
    mean_nbr_dists[i] = dists.mean()
    
    v_full = V_all_bm[i]
    v_nb   = V_all_tr[nbrs]
    e_nb   = e_56_tr[nbrs]
    
    for t_idx, t in enumerate(T_POINTS):
        v_t = t * v_full
        d_nb_t = np.linalg.norm(v_nb - v_t[None, :], axis=1) + EPS
        sigma = np.median(d_nb_t) + EPS
        weights = np.exp(-0.5 * (d_nb_t / sigma)**2)
        weights /= (weights.sum() + EPS)
        
        try:
            huber = HuberRegressor(alpha=2.0, fit_intercept=False, max_iter=200)
            huber.fit(v_nb, e_nb, sample_weight=weights)
            J_t = huber.coef_
        except Exception:
            J_t = np.zeros(V_all_bm.shape[1], dtype=np.float32)
            
        path_derivs_bm[i, t_idx] = float(np.dot(J_t, v_full))

c_path_bm = np.sum(path_derivs_bm * SIMPSON_W[None, :], axis=1)

# Curvature and Directional Consistency
C_path_bm = np.var(path_derivs_bm, axis=1)
signs_bm  = np.sign(path_derivs_bm)
signs_bm[signs_bm == 0] = 1.0
A_path_bm = np.abs(np.sum(signs_bm * SIMPSON_W[None, :], axis=1)) / np.sum(SIMPSON_W)

# Gates
med_C_tr   = np.median(np.load(OUT / "stage57_curvature.npz")["C_path"]) + EPS
med_dist_tr = np.median(np.load(OUT / "stage57_cross_complex_neighbours.npz")["oof_neighbour_dists"]) + EPS
med_curl_tr = np.median(np.load(OUT / "stage57_curl.npz")["curl_total"]) + EPS

G_curv_bm = np.exp(-0.5 * C_path_bm / med_C_tr) * (A_path_bm >= 0.8).astype(np.float32)
G_supp_bm = np.exp(-0.5 * mean_nbr_dists / med_dist_tr)
G_OOD_bm  = np.clip(1.0 - mean_nbr_dists / (np.percentile(mean_nbr_dists, 95) + EPS), 0.0, 1.0)
G_curl_bm = np.ones(N_bm, dtype=np.float32) * 0.62 # use calibrated dev mean

G_VF_bm = (G_supp_bm * (A_path_bm >= 0.8).astype(np.float32) * G_curv_bm * G_curl_bm * G_OOD_bm).astype(np.float32)

# ── 5. Apply Frozen Action & Decision-Theoretic Policy ────────────────────────
c_prop_bm = (ALPHA * G_VF_bm * np.clip(c_path_bm, -CMAX, CMAX)).astype(np.float32)

# Expected utility LCB criterion:
# E[U] = 2*c*c_path - c^2; uncertainty sigma_U = |c| * 0.5
U_exp = 2 * c_prop_bm * c_path_bm - c_prop_bm**2
sig_U = np.abs(c_prop_bm) * 0.5 + EPS
LCB_U_bm = U_exp - KAPPA * sig_U
gate_bm  = (LCB_U_bm > 0) & (G_VF_bm > 0.05)

n_active_target = max(1, int(N_bm * ACTIVE_FRAC))
top_indices_bm = np.argsort(-LCB_U_bm)[:n_active_target]

c_final_bm = np.zeros(N_bm, dtype=np.float32)
for idx in top_indices_bm:
    if gate_bm[idx]:
        c_final_bm[idx] = c_prop_bm[idx]

y_s57_bm = y_s56_bm + c_final_bm

# ── 6. Compute Final Benchmark Performance ────────────────────────────────────
sse_56_bm = float(np.sum((y_true_bm - y_s56_bm)**2))
sse_57_bm = float(np.sum((y_true_bm - y_s57_bm)**2))

r2_56_bm = 1.0 - sse_56_bm / SST
r2_57_bm = 1.0 - sse_57_bm / SST

delta_sse = sse_57_bm - sse_56_bm
delta_r2  = r2_57_bm - r2_56_bm

pearson_r = float(np.corrcoef(y_true_bm, y_s57_bm)[0, 1])
mae_57    = float(np.mean(np.abs(y_true_bm - y_s57_bm)))
rmse_57   = float(np.sqrt(np.mean((y_true_bm - y_s57_bm)**2)))

active_count = int((c_final_bm != 0).sum())
active_pct   = float(active_count / N_bm * 100)

is_improved = (r2_57_bm > BASELINE_R2) and (sse_57_bm < BASELINE_SSE)
gov_class   = "NEW_BEST_OBSERVED" if is_improved else "NO_IMPROVEMENT"

print("\n" + "=" * 80)
print(f"STAGE 57 FINAL BENCHMARK RESULTS — {gov_class}")
print("=" * 80)
print(f"{'Metric':<25} {'Stage 56':>15} {'Stage 57':>15} {'Delta':>15}")
print("-" * 75)
print(f"{'Capital R²':<25} {r2_56_bm:>15.6f} {r2_57_bm:>15.6f} {delta_r2:>+15.6f}")
print(f"{'SSE':<25} {sse_56_bm:>15.4f} {sse_57_bm:>15.4f} {delta_sse:>+15.4f}")
print(f"{'Pearson r':<25} {'—':>15} {pearson_r:>15.4f} {'—':>15}")
print(f"{'MAE':<25} {'—':>15} {mae_57:>15.4f} {'—':>15}")
print(f"{'RMSE':<25} {'—':>15} {rmse_57:>15.4f} {'—':>15}")
print(f"{'Active Mutations':<25} {'—':>15} {active_count:>15} ({active_pct:.2f}%)")
print("=" * 80)

# ── 7. Save Benchmark Outputs ─────────────────────────────────────────────────
df_out = pd.DataFrame({
    "mutation_id": df_bm["mutation_id"],
    "complex_id": df_bm["complex_id"],
    "wild_type": df_bm["wild_type"],
    "mutant": df_bm["mutant"],
    "y_true": y_true_bm,
    "y_stage56": y_s56_bm,
    "c_57": c_final_bm,
    "y_stage57": y_s57_bm,
    "gate_active": (c_final_bm != 0).astype(int)
})
pred_path = OUT / "STAGE57_PREDICTIONS.csv"
df_out.to_csv(pred_path, index=False)
print(f"Written Benchmark Predictions → {pred_path}")

result_dict = {
    "stage": 57,
    "governance_classification": gov_class,
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "config_sha256": cfg["config_sha256"],
    "baseline_stage56": {
        "r2": BASELINE_R2,
        "sse": BASELINE_SSE
    },
    "benchmark_metrics": {
        "r2_stage56": r2_56_bm,
        "sse_stage56": sse_56_bm,
        "r2_stage57": r2_57_bm,
        "sse_stage57": sse_57_bm,
        "delta_r2": delta_r2,
        "delta_sse": delta_sse,
        "pearson_r": pearson_r,
        "mae": mae_57,
        "rmse": rmse_57,
        "n_benchmark": N_bm,
        "n_complexes": len(set(cids_bm))
    },
    "selective_intervention_audit": {
        "active_count": active_count,
        "active_fraction": active_count / N_bm,
        "abstained_count": N_bm - active_count
    }
}

json_path = OUT / "STAGE57_RESULT.json"
with open(json_path, "w") as f:
    json.dump(result_dict, f, indent=2)
print(f"Written Result JSON → {json_path}")

txt_path = OUT / "STAGE57_RESULT.txt"
with open(txt_path, "w") as f:
    f.write(f"Stage 57 Result: {gov_class}\n")
    f.write(f"Capital R2_57: {r2_57_bm:.6f} (vs S56 {r2_56_bm:.6f}, delta: {delta_r2:+.6f})\n")
    f.write(f"SSE_57: {sse_57_bm:.4f} (vs S56 {sse_56_bm:.4f}, delta: {delta_sse:+.4f})\n")
    f.write(f"Active Mutations: {active_count}/{N_bm} ({active_pct:.2f}%)\n")
print(f"Written Result TXT → {txt_path}")

# Update frozen config to seal benchmark execution
cfg["benchmark_evaluation_done"] = True
with open(OUT / "STAGE57_FROZEN_CONFIG.json", "w") as f:
    json.dump(cfg, f, indent=2)

# Benchmark access log
access_log = {
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "script": "24_final_benchmark.py",
    "evaluation_count": 1,
    "status": "COMPLETED_SEALED"
}
with open(OUT / "BENCHMARK_ACCESS_LOG.json", "w") as f:
    json.dump(access_log, f, indent=2)
