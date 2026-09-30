"""
Stage 59 — Step 14: Overlap and Common Support Gate G_overlap.
Constructs multi-criteria target-free causal support gate:
  G_overlap = G_support * G_propensity * G_diversity * G_homogeneity
where:
  - G_support: proximity of matched WT background controls
  - G_propensity: overlap weight from propensity model
  - G_diversity: fraction of unique cross-complex controls (>= 5 complexes)
  - G_homogeneity: within-prototype effect stability discount
Outputs stage59_overlap_gate.csv and .npz.
"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path("results/stage59")
match_data = np.load(OUT / "stage59_matched_controls.npz", allow_pickle=True)
prop_data  = np.load(OUT / "stage59_propensity_scores.npz", allow_pickle=True)
het_data   = np.load(OUT / "stage59_effect_heterogeneity.npz", allow_pickle=True)
cf_data    = np.load(OUT / "stage59_counterfactual_matches.npz", allow_pickle=True)
df_oof     = pd.read_csv(OUT / "stage59_oof_residuals.csv")

folds = np.array(df_oof["fold"].values, dtype=int)
N     = len(df_oof)
EPS   = 1e-7

mean_match_dist = match_data["mean_match_dist"]
n_control_cids  = match_data["n_control_cids"]
overlap_w       = prop_data["overlap_weights"]
G_homogeneity   = het_data["G_homogeneity_dev"]
mean_cf_dists   = cf_data["mean_cf_dists"]

med_match_dist = np.median(mean_match_dist) + EPS
med_cf_dist    = np.median(mean_cf_dists) + EPS

# 1. Matching Proximity Support Gate
G_support = np.exp(-0.5 * mean_match_dist / med_match_dist).astype(np.float32)

# 2. Counterfactual Match Proximity Gate
G_cf_support = np.exp(-0.5 * mean_cf_dists / med_cf_dist).astype(np.float32)

# 3. Propensity Overlap Gate
G_propensity = np.clip(overlap_w, 0.0, 1.0).astype(np.float32)

# 4. Cross-Complex Diversity Gate (linear ramp up to 8 unique complexes)
G_diversity = np.clip(n_control_cids / 8.0, 0.0, 1.0).astype(np.float32)

# Composite Causal Overlap Gate
G_overlap = (G_support * G_cf_support * G_propensity * G_diversity * G_homogeneity).astype(np.float32)

print("=" * 75)
print("STAGE 59 — CAUSAL OVERLAP AND COMMON SUPPORT GATE")
print("=" * 75)
print(f"  G_support Mean ± Std    : {G_support.mean():.4f} ± {G_support.std():.4f}")
print(f"  G_cf_support Mean ± Std : {G_cf_support.mean():.4f} ± {G_cf_support.std():.4f}")
print(f"  G_propensity Mean ± Std : {G_propensity.mean():.4f} ± {G_propensity.std():.4f}")
print(f"  G_diversity Mean ± Std  : {G_diversity.mean():.4f} ± {G_diversity.std():.4f}")
print(f"  G_homogeneity Mean ± Std: {G_homogeneity.mean():.4f} ± {G_homogeneity.std():.4f}")
print(f"  Composite G_overlap Mean: {G_overlap.mean():.4f} (fraction > 0.05: {(G_overlap > 0.05).mean()*100:.1f}%)")

df_gate = pd.DataFrame({
    "mutation_id": df_oof["mutation_id"],
    "complex_id": df_oof["complex_id"],
    "fold": folds,
    "G_support": G_support,
    "G_cf_support": G_cf_support,
    "G_propensity": G_propensity,
    "G_diversity": G_diversity,
    "G_homogeneity": G_homogeneity,
    "G_overlap": G_overlap
})
csv_path = OUT / "stage59_overlap_gate.csv"
df_gate.to_csv(csv_path, index=False)
print(f"\nWritten Overlap Gate CSV → {csv_path}")

npz_path = OUT / "stage59_overlap_gate.npz"
np.savez_compressed(
    npz_path,
    G_overlap=G_overlap,
    G_support=G_support,
    G_cf_support=G_cf_support,
    G_propensity=G_propensity,
    G_diversity=G_diversity,
    G_homogeneity=G_homogeneity
)
print(f"Written Overlap Gate NPZ → {npz_path}")
