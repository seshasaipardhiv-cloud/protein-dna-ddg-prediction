"""
Stage 56 — Step 16: Negative controls (≥1000 repetitions each).
10 null configurations testing whether the model learns genuine signal.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import json

OUT = Path("results/stage56")

oof_policy  = pd.read_csv("results/stage55/stage55_oof_policy.csv")
orth        = np.load(OUT / "stage56_orthogonal_signals.npz", allow_pickle=True)
trust_df    = pd.read_csv(OUT / "stage56_relational_trust.csv")
with open(OUT / "stage56_winner_config.json") as f:
    winner_cfg = json.load(f)

e_55       = orth["e_55"].astype(np.float32)
delta_hat  = orth["delta_hat"].astype(np.float32)
r_hat      = orth["r_hat"].astype(np.float32)
b_hat      = orth["b_hat"].astype(np.float32)
usable     = orth["usable"].astype(bool)
folds_tr   = orth["folds_tr"]
cids_tr    = orth["cids_tr"]
G_rel      = trust_df["G_rel"].values.astype(np.float32)

y_s55      = oof_policy["y_stage55_dev"].values.astype(np.float32)
y_true     = oof_policy["y_true"].values.astype(np.float32)
best_cmax  = float(winner_cfg["winner_cmax"])
sse_s55    = float(np.sum((y_true - y_s55)**2))

N_REPS = 1000
rng    = np.random.default_rng(42)

def apply_correction(delta_h, r_h, b_h, g_rel, cmax, e_ref, kappa=1.0):
    c_raw  = (0.5*delta_h + 0.3*r_h + 0.2*b_h) * g_rel
    c_clip = np.clip(c_raw, -cmax, cmax)
    U      = 2*c_clip*e_ref - c_clip**2
    sigma  = np.abs(c_clip)*0.5 + 1e-6
    gate   = (U - kappa*sigma) > 0
    return np.where(gate, c_clip, 0.0)

def run_null(null_id, name, permuter):
    delta_ssqs = []
    for rep in range(N_REPS):
        d_h, r_h, b_h, g_r, e_r = permuter(rng)
        c = apply_correction(d_h, r_h, b_h, g_r, best_cmax, e_r)
        sse = float(np.sum((y_true - y_s55 - c)**2))
        delta_ssqs.append(sse - sse_s55)
    arr = np.array(delta_ssqs)
    return {
        "null_id":          null_id,
        "name":             name,
        "mean_delta_sse":   float(arr.mean()),
        "median_delta_sse": float(np.median(arr)),
        "std_delta_sse":    float(arr.std()),
        "ci_lo":            float(np.percentile(arr, 2.5)),
        "ci_hi":            float(np.percentile(arr, 97.5)),
        "frac_beat_s55":    float((arr < 0).mean()),
        "empirical_p":      float((arr <= winner_cfg["winner_delta_sse"]).mean()),
    }

# True winner ΔSSE
winner_delta = float(winner_cfg["winner_delta_sse"])
print(f"Winner ΔSSE = {winner_delta:.6f}")

null_results = []

# 1. Residual permutation
null_results.append(run_null(1, "Residual permutation",
    lambda r: (r.permutation(delta_hat), r.permutation(r_hat),
               r.permutation(b_hat), G_rel, e_55)))

# 2. Target permutation
null_results.append(run_null(2, "Target permutation",
    lambda r: (delta_hat, r_hat, b_hat, G_rel, r.permutation(e_55))))

# 3. Operator permutation
null_results.append(run_null(3, "Operator permutation",
    lambda r: (r.permutation(delta_hat), r_hat, b_hat, G_rel, e_55)))

# 4. PDB permutation (shuffle complex assignments)
null_results.append(run_null(4, "PDB permutation",
    lambda r: (r.permutation(delta_hat), r.permutation(r_hat),
               r.permutation(b_hat), r.permutation(G_rel), e_55)))

# 5. Complex fingerprint permutation (b_hat permuted)
null_results.append(run_null(5, "Complex fingerprint permutation",
    lambda r: (delta_hat, r_hat, r.permutation(b_hat), G_rel, e_55)))

# 6. Pairwise neighbour randomization (r_hat permuted)
null_results.append(run_null(6, "Pairwise neighbour randomization",
    lambda r: (delta_hat, r.permutation(r_hat), b_hat, G_rel, e_55)))

# 7. Cycle randomization (G_rel randomly perturbed)
null_results.append(run_null(7, "Cycle randomization",
    lambda r: (delta_hat, r_hat, b_hat,
               r.uniform(0, 1, size=len(G_rel)).astype(np.float32), e_55)))

# 8. Sign reversal
null_results.append(run_null(8, "Sign reversal",
    lambda r: (-delta_hat, -r_hat, -b_hat, G_rel, e_55)))

# 9. Random trust gate
null_results.append(run_null(9, "Random trust gate",
    lambda r: (delta_hat, r_hat, b_hat,
               r.uniform(0, 1, size=len(G_rel)).astype(np.float32), e_55)))

# 10. Random correction magnitude
null_results.append(run_null(10, "Random correction magnitude",
    lambda r: (r.normal(0, delta_hat.std(), len(delta_hat)).astype(np.float32),
               r.normal(0, r_hat.std(),     len(r_hat)).astype(np.float32),
               r.normal(0, b_hat.std(),     len(b_hat)).astype(np.float32),
               G_rel, e_55)))

nc_df = pd.DataFrame(null_results)

print("=" * 60)
print("STAGE 56 — NEGATIVE CONTROLS")
print("=" * 60)
print(nc_df[["null_id","name","mean_delta_sse","ci_lo","ci_hi","frac_beat_s55"]].to_string(index=False))

nc_df.to_csv(OUT / "stage56_negative_controls.csv", index=False)
print(f"\nWritten → {OUT / 'stage56_negative_controls.csv'}")
