"""
Stage 56 — Step 23: Statistical significance testing.
5000 paired mutation bootstrap, 5000 PDB-clustered bootstrap, 10000 permutations.
"""
import pandas as pd
import numpy as np
import json
from pathlib import Path

OUT = Path("results/stage56")

preds  = pd.read_csv(OUT / "STAGE56_PREDICTIONS.csv")
with open(OUT / "STAGE56_RESULT.json") as f:
    result = json.load(f)

y_true   = preds["y_true"].values.astype(np.float64)
y_s55    = preds["y_stage55"].values.astype(np.float64)
y_s56    = preds["y_stage56"].values.astype(np.float64)
cids_bm  = preds["complex_id"].values

SST      = 1444.0118
e_s55    = (y_true - y_s55)**2
e_s56    = (y_true - y_s56)**2
diff     = e_s55 - e_s56   # positive = s56 better
true_delta_sse = float(e_s56.sum() - e_s55.sum())

N     = len(y_true)
N_BS  = 5000
N_PER = 10000
rng   = np.random.default_rng(2025)

# ── 1. Paired mutation bootstrap ───────────────────────────────────────────────
bs_delta_sse_mut = []
for _ in range(N_BS):
    idx = rng.integers(0, N, size=N)
    delta = float(e_s56[idx].sum() - e_s55[idx].sum())
    bs_delta_sse_mut.append(delta)

arr_mut = np.array(bs_delta_sse_mut)
ci_lo_mut = float(np.percentile(arr_mut, 2.5))
ci_hi_mut = float(np.percentile(arr_mut, 97.5))
p_mut     = float((arr_mut >= 0).mean())

# ── 2. PDB-clustered bootstrap ─────────────────────────────────────────────────
unique_cids = np.unique(cids_bm)
n_cids      = len(unique_cids)
cid_idx_map = {cid: np.where(cids_bm == cid)[0] for cid in unique_cids}

bs_delta_sse_cid = []
for _ in range(N_BS):
    sampled_cids = rng.choice(unique_cids, size=n_cids, replace=True)
    idx = np.concatenate([cid_idx_map[c] for c in sampled_cids])
    delta = float(e_s56[idx].sum() - e_s55[idx].sum())
    bs_delta_sse_cid.append(delta)

arr_cid = np.array(bs_delta_sse_cid)
ci_lo_cid = float(np.percentile(arr_cid, 2.5))
ci_hi_cid = float(np.percentile(arr_cid, 97.5))
p_cid     = float((arr_cid >= 0).mean())

# ── 3. Paired permutation test ─────────────────────────────────────────────────
perm_deltas = []
for _ in range(N_PER):
    signs = rng.choice([-1, 1], size=N)
    perm_diff = diff * signs
    perm_deltas.append(float(-perm_diff.sum()))  # negative because diff = s55-s56 advantage

arr_perm = np.array(perm_deltas)
p_perm   = float((arr_perm <= true_delta_sse).mean())

# Delta R² 
r2_s55  = 1 - e_s55.sum() / SST
r2_s56  = 1 - e_s56.sum() / SST
delta_r2 = r2_s56 - r2_s55

print("=" * 60)
print("STAGE 56 — STATISTICAL SIGNIFICANCE TESTS")
print("=" * 60)
print(f"\nTrue ΔR²  = {delta_r2:+.6f}")
print(f"True ΔSSE = {true_delta_sse:+.4f}")
print(f"\nPaired mutation bootstrap (N=5000):")
print(f"  95% CI : [{ci_lo_mut:.4f}, {ci_hi_mut:.4f}]")
print(f"  p-value: {p_mut:.4f}")
print(f"\nPDB-clustered bootstrap (N=5000):")
print(f"  95% CI : [{ci_lo_cid:.4f}, {ci_hi_cid:.4f}]")
print(f"  p-value: {p_cid:.4f}")
print(f"\nPaired permutation test (N=10000):")
print(f"  p-value: {p_perm:.4f}")

stats = {
    "delta_r2":                float(delta_r2),
    "delta_sse":               float(true_delta_sse),
    "paired_mutation_bs_ci_lo": ci_lo_mut,
    "paired_mutation_bs_ci_hi": ci_hi_mut,
    "paired_mutation_bs_p":    p_mut,
    "pdb_clustered_bs_ci_lo":  ci_lo_cid,
    "pdb_clustered_bs_ci_hi":  ci_hi_cid,
    "pdb_clustered_bs_p":      p_cid,
    "paired_permutation_p":    p_perm,
}

with open(OUT / "stage56_statistical_tests.json", "w") as f:
    json.dump(stats, f, indent=2)
print(f"\nWritten → {OUT / 'stage56_statistical_tests.json'}")
