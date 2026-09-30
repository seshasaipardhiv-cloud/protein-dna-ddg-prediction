"""
Stage 56 — Step 22: Final benchmark evaluation (runs exactly once).
Unlocks benchmark access, applies frozen Stage 56 policy to 976 benchmark mutations.
"""
import pandas as pd
import numpy as np
import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone

OUT = Path("results/stage56")

# ── 1. Unlock benchmark ────────────────────────────────────────────────────────
with open(OUT / "STAGE56_FROZEN_CONFIG.json") as f:
    frozen = json.load(f)

assert not frozen.get("benchmark_evaluation_done", False), \
    "BENCHMARK ALREADY EVALUATED — cannot run twice!"

frozen["benchmark_access_allowed"] = True

STAGE55_R2  = frozen["baseline_r2"]
STAGE55_SSE = frozen["baseline_sse"]
SST         = frozen["sst"]
BEST_CMAX   = float(frozen["winner_cmax"])
KAPPA       = float(frozen.get("kappa", 1.0))

# ── 2. Load benchmark predictions from Stage 55 ────────────────────────────────
s55_bm = pd.read_csv("results/stage55/STAGE55_PREDICTIONS.csv")
y_true_bm  = s55_bm["y_true"].values.astype(np.float32)
y_s55_bm   = s55_bm["y_pred"].values.astype(np.float32)
cids_bm    = s55_bm["complex_id"].values.astype(str)

# Load benchmark features
feat    = np.load("results/stage55/stage55_features.npz", allow_pickle=True)
X_bm    = feat["X_bm"].astype(np.float32)
wt_bm   = feat["wt_bm"]
mut_bm  = feat["mut_bm"]
cids_bm_feat = feat["cids_bm"]

# Verify alignment
assert len(y_true_bm) == len(X_bm), f"Benchmark size mismatch: {len(y_true_bm)} vs {len(X_bm)}"
assert (cids_bm == cids_bm_feat.astype(str)).all(), "Complex ID mismatch!"

# ── 3. Build benchmark signals ─────────────────────────────────────────────────
# Signal B: delta_hat — retrain on all development data, predict on benchmark
orth        = np.load(OUT / "stage56_orthogonal_signals.npz", allow_pickle=True)
X_tr        = feat["X_tr"].astype(np.float32)
wt_tr       = feat["wt_tr"]
mut_tr      = feat["mut_tr"]
cids_tr     = feat["cids_tr"]
folds_tr    = feat["folds_tr"]
decomp      = pd.read_csv(OUT / "stage56_oof_residual_decomposition.csv")
oof_r       = pd.read_csv("results/stage55/stage55_oof_residuals.csv")

# AA property deltas
AA_PROPS = {
    'A':{'charge':0,'hydro':1.8,'vol':67,'polar':0,'arom':0,'don':1,'acc':1},
    'R':{'charge':1,'hydro':-4.5,'vol':148,'polar':1,'arom':0,'don':5,'acc':3},
    'N':{'charge':0,'hydro':-3.5,'vol':96,'polar':1,'arom':0,'don':2,'acc':3},
    'D':{'charge':-1,'hydro':-3.5,'vol':91,'polar':1,'arom':0,'don':1,'acc':4},
    'C':{'charge':0,'hydro':2.5,'vol':86,'polar':0,'arom':0,'don':1,'acc':1},
    'E':{'charge':-1,'hydro':-3.5,'vol':109,'polar':1,'arom':0,'don':1,'acc':4},
    'Q':{'charge':0,'hydro':-3.5,'vol':114,'polar':1,'arom':0,'don':2,'acc':3},
    'G':{'charge':0,'hydro':-0.4,'vol':48,'polar':0,'arom':0,'don':1,'acc':1},
    'H':{'charge':0,'hydro':-3.2,'vol':118,'polar':1,'arom':1,'don':2,'acc':3},
    'I':{'charge':0,'hydro':4.5,'vol':124,'polar':0,'arom':0,'don':1,'acc':1},
    'L':{'charge':0,'hydro':3.8,'vol':124,'polar':0,'arom':0,'don':1,'acc':1},
    'K':{'charge':1,'hydro':-3.9,'vol':135,'polar':1,'arom':0,'don':3,'acc':1},
    'M':{'charge':0,'hydro':1.9,'vol':124,'polar':0,'arom':0,'don':1,'acc':1},
    'F':{'charge':0,'hydro':2.8,'vol':135,'polar':0,'arom':1,'don':1,'acc':1},
    'P':{'charge':0,'hydro':-1.6,'vol':90,'polar':0,'arom':0,'don':0,'acc':1},
    'S':{'charge':0,'hydro':-0.8,'vol':73,'polar':1,'arom':0,'don':2,'acc':2},
    'T':{'charge':0,'hydro':-0.7,'vol':93,'polar':1,'arom':0,'don':2,'acc':2},
    'W':{'charge':0,'hydro':-0.9,'vol':163,'polar':0,'arom':1,'don':2,'acc':1},
    'Y':{'charge':0,'hydro':-1.3,'vol':141,'polar':1,'arom':1,'don':2,'acc':2},
    'V':{'charge':0,'hydro':4.2,'vol':105,'polar':0,'arom':0,'don':1,'acc':1},
    'X':{'charge':0,'hydro':0,'vol':0,'polar':0,'arom':0,'don':0,'acc':0},
}
PROP_KEYS = ['charge','hydro','vol','polar','arom','don','acc']

def mutation_delta(wt, mut):
    w = AA_PROPS.get(str(wt).upper(), AA_PROPS['X'])
    m = AA_PROPS.get(str(mut).upper(), AA_PROPS['X'])
    return np.array([m[k]-w[k] for k in PROP_KEYS], dtype=np.float32)

deltas_tr = np.array([mutation_delta(wt_tr[i], mut_tr[i]) for i in range(len(wt_tr))], dtype=np.float32)
deltas_bm = np.array([mutation_delta(wt_bm[i], mut_bm[i]) for i in range(len(wt_bm))], dtype=np.float32)

oof_policy = pd.read_csv("results/stage55/stage55_oof_policy.csv")
s55_action_tr = oof_policy["policy_action"].values.reshape(-1,1).astype(np.float32)
s55_action_bm = s55_bm["policy_action"].values.reshape(-1,1).astype(np.float32)

X_aug_tr = np.hstack([X_tr, deltas_tr, s55_action_tr])
X_aug_bm = np.hstack([X_bm, deltas_bm, s55_action_bm])

# Retrain relative residual model on ALL dev data
decomp = decomp.merge(
    oof_r[["mutation_id","mutation_operator"]].drop_duplicates(),
    on="mutation_id", how="left"
)
usable_mask = decomp["usable"].values.astype(bool)
z_target    = decomp["z_centered"].values.astype(np.float32)

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

model_delta = Pipeline([
    ("sc", StandardScaler()),
    ("reg", GradientBoostingRegressor(
        n_estimators=200, max_depth=3, learning_rate=0.05,
        subsample=0.8, min_samples_leaf=5, random_state=42
    ))
])
valid_tr = usable_mask & np.isfinite(z_target)
model_delta.fit(X_aug_tr[valid_tr], z_target[valid_tr])
delta_hat_bm = model_delta.predict(X_aug_bm).astype(np.float32)

# Signal C: operator graph on benchmark
op_df = pd.read_csv(OUT / "stage56_operator_graph.csv")
op_mu_map = dict(zip(op_df["operator"], op_df["mu_delta_shrunk"]))
r_hat_bm  = np.array([
    op_mu_map.get(f"{wt_bm[i]}→{mut_bm[i]}", 0.0)
    for i in range(len(wt_bm))
], dtype=np.float32)

# Signal A: complex bias on benchmark
fp = np.load(OUT / "stage56_complex_fingerprint.npz", allow_pickle=True)
Xc_bm = fp["Xc_bm"].astype(np.float32)
Xc_tr = fp["Xc_tr"].astype(np.float32)
from sklearn.linear_model import Ridge
model_b = Pipeline([("sc", StandardScaler()), ("r", Ridge(alpha=10.0))])
complex_bias = oof_policy.copy()
complex_bias["e_55"] = oof_policy["y_true"] - oof_policy["y_stage55_dev"]
cid_b_map = complex_bias.groupby("complex_id")["e_55"].median().to_dict()
b_tr = np.array([cid_b_map.get(c, 0.0) for c in cids_tr], dtype=np.float32)
model_b.fit(Xc_tr, b_tr)
b_hat_bm = model_b.predict(Xc_bm).astype(np.float32)

# Trust gate on benchmark
trust_bm_records = []
op_n_cids   = dict(zip(op_df["operator"], op_df["n_complexes"]))
op_trusted  = dict(zip(op_df["operator"], op_df["trusted"]))
op_mad_d    = dict(zip(op_df["operator"], op_df["mad_delta"]))
op_cycle_c  = {op: (float(v) if not __import__("math").isnan(float(v)) else 0.3) for op, v in zip(op_df["operator"], op_df["cycle_consistency"] if "cycle_consistency" in op_df.columns else [0.3]*len(op_df))}

for i in range(len(wt_bm)):
    op = f"{wt_bm[i]}→{mut_bm[i]}"
    n_sup  = op_n_cids.get(op, 0)
    is_tr  = op_trusted.get(op, False)
    mad_d  = op_mad_d.get(op, 1.0)
    cc     = op_cycle_c.get(op, 0.3)
    if np.isnan(cc): cc = 0.3
    if np.isnan(mad_d): mad_d = 1.0
    mad_w  = 1.0 / (1.0 + float(mad_d))
    n_w    = min(1.0, n_sup / 10.0)
    G_bm   = 0.30*float(is_tr) + 0.25*n_w + 0.25*mad_w + 0.20*float(cc)
    trust_bm_records.append(min(1.0, max(0.0, G_bm)))
G_rel_bm = np.array(trust_bm_records, dtype=np.float32)

# ── 4. Apply frozen correction ─────────────────────────────────────────────────
def safe_scale(x):
    s = np.nanstd(x)
    return x / (s + 1e-8) if s > 0 else x

c_raw_bm  = (0.5*safe_scale(delta_hat_bm) + 0.3*safe_scale(r_hat_bm) + 0.2*safe_scale(b_hat_bm)) * G_rel_bm
c_clip_bm = np.clip(c_raw_bm, -BEST_CMAX, BEST_CMAX)

U_bm      = 2*c_clip_bm*y_s55_bm - c_clip_bm**2  # approximate e_55 ≈ y_s55 - y_true; use raw here
sigma_bm  = np.abs(c_clip_bm)*0.5 + 1e-6
LCB_bm    = U_bm - KAPPA*sigma_bm
gate_bm   = LCB_bm > 0

# Note: at benchmark time we can't observe y_true; use y_s55 as proxy for LCB
# The gate uses predicted utility; actual utility is evaluated post-hoc
c_final_bm = np.where(gate_bm, c_clip_bm, 0.0)
y_s56_bm   = y_s55_bm + c_final_bm

# ── 5. Metrics ─────────────────────────────────────────────────────────────────
sse_s55_bm = float(np.sum((y_true_bm - y_s55_bm)**2))
sse_s56_bm = float(np.sum((y_true_bm - y_s56_bm)**2))
r2_s55     = 1 - sse_s55_bm / SST
r2_s56     = 1 - sse_s56_bm / SST
delta_sse  = sse_s56_bm - sse_s55_bm
delta_r2   = r2_s56 - r2_s55
mae_s56    = float(np.mean(np.abs(y_true_bm - y_s56_bm)))
rmse_s56   = float(np.sqrt(np.mean((y_true_bm - y_s56_bm)**2)))
pearson_r  = float(np.corrcoef(y_true_bm, y_s56_bm)[0,1])

n_active   = int((c_final_bm != 0).sum())
n_bm       = len(y_true_bm)
n_cids_bm  = len(set(cids_bm))

print("=" * 80)
print("STAGE 56 — FINAL BENCHMARK (EVALUATED ONCE)")
print("=" * 80)
print(f"\nN = {n_bm}, complexes = {n_cids_bm}, SST = {SST}")
print(f"\n{'Metric':<20} {'Stage 55':>15} {'Stage 56':>15} {'Delta':>12}")
print("-" * 65)
print(f"{'Capital R²':<20} {r2_s55:>15.6f} {r2_s56:>15.6f} {delta_r2:>+12.6f}")
print(f"{'SSE':<20} {sse_s55_bm:>15.4f} {sse_s56_bm:>15.4f} {delta_sse:>+12.4f}")
print(f"{'MAE':<20} {'—':>15} {mae_s56:>15.4f} {'—':>12}")
print(f"{'RMSE':<20} {'—':>15} {rmse_s56:>15.4f} {'—':>12}")
print(f"{'Pearson r':<20} {'—':>15} {pearson_r:>15.4f} {'—':>12}")
print(f"\nActive mutations: {n_active}/{n_bm} ({n_active/n_bm*100:.2f}%)")

if r2_s56 > r2_s55 and sse_s56_bm < sse_s55_bm:
    gov_class = "NEW_BEST_OBSERVED"
    print(f"\n✅ STAGE 56 BEATS STAGE 55: {gov_class}")
else:
    gov_class = "NO_IMPROVEMENT"
    print(f"\n❌ STAGE 56 DID NOT BEAT STAGE 55: {gov_class}")

# ── 6. Save results ────────────────────────────────────────────────────────────
preds_df = s55_bm[["mutation_id","complex_id","wild_type","mutant","y_true","y_pred"]].copy()
preds_df = preds_df.rename(columns={"y_pred": "y_stage55"})
preds_df["c_correction"] = c_final_bm
preds_df["y_stage56"]    = y_s56_bm
preds_df["gate_active"]  = gate_bm.astype(int)
preds_df.to_csv(OUT / "STAGE56_PREDICTIONS.csv", index=False)

result_json = {
    "stage": 56,
    "governance_classification": gov_class,
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "config_sha256": frozen["config_sha256"],
    "baseline_stage55": {"r2": STAGE55_R2, "sse": STAGE55_SSE},
    "benchmark_metrics": {
        "r2_stage55":   float(r2_s55),
        "sse_stage55":  float(sse_s55_bm),
        "r2_stage56":   float(r2_s56),
        "sse_stage56":  float(sse_s56_bm),
        "delta_r2":     float(delta_r2),
        "delta_sse":    float(delta_sse),
        "pearson_r":    float(pearson_r),
        "mae":          float(mae_s56),
        "rmse":         float(rmse_s56),
        "n_benchmark":  n_bm,
        "n_complexes":  n_cids_bm,
    },
    "selective_intervention_audit": {
        "active_count":    n_active,
        "active_fraction": float(n_active/n_bm),
        "abstained_count": n_bm - n_active,
    },
}

with open(OUT / "STAGE56_RESULT.json", "w") as f:
    json.dump(result_json, f, indent=2)

with open(OUT / "STAGE56_RESULT.txt", "w") as f:
    f.write(f"STAGE 56 BENCHMARK RESULT\n")
    f.write(f"{'='*40}\n")
    f.write(f"Governance: {gov_class}\n")
    f.write(f"R²  (Stage56): {r2_s56:.6f}\n")
    f.write(f"SSE (Stage56): {sse_s56_bm:.4f}\n")
    f.write(f"ΔR²  vs Stage55: {delta_r2:+.6f}\n")
    f.write(f"ΔSSE vs Stage55: {delta_sse:+.4f}\n")

# Update benchmark access log
frozen["benchmark_access_allowed"] = True
frozen["benchmark_evaluation_done"] = True
with open(OUT / "STAGE56_FROZEN_CONFIG.json", "w") as f:
    json.dump(frozen, f, indent=2)

with open(OUT / "BENCHMARK_ACCESS_LOG.json", "w") as f:
    json.dump({"accessed_at": datetime.now(timezone.utc).isoformat(),
               "stage": 56, "result": gov_class}, f, indent=2)

print(f"\nWritten → {OUT / 'STAGE56_PREDICTIONS.csv'}")
print(f"Written → {OUT / 'STAGE56_RESULT.json'}")
