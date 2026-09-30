"""
Stage 58 — Step 04: Build Local Environment Descriptor (q).
Constructs an 8-dimensional compact structural environment descriptor q:
  1. Interface contact density (contact_density)
  2. Complex packing state (rsa_complex)
  3. H-bond environment (hb_total)
  4. Electrostatic contact environment (contacts_NO)
  5. Polar/nonpolar interaction balance (polar / (polar + nonpolar + 1))
  6. Wild-type local solvent accessibility (wt_sasa)
  7. Network centrality / structural flexibility (rin_degree)
  8. Local DNA/interface proximity (min_dna_distance)
Normalizes strictly inside training folds.
Outputs stage58_mutation_environment.npz.
"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path("results/stage58")
df_pda_tr = pd.read_parquet("results/stage42/pda_features_train_clean.parquet")
df_pda_bm = pd.read_parquet("results/stage42/pda_features_bench.parquet")
df_oof    = pd.read_csv(OUT / "stage58_oof_residuals.csv")

folds_tr = df_oof["fold"].values.astype(int)
N_tr     = len(df_oof)
N_bm     = len(df_pda_bm)

def extract_env_features(df):
    f1 = df["contact_density"].values.astype(np.float32)
    f2 = df["rsa_complex"].values.astype(np.float32)
    f3 = df["hb_total"].values.astype(np.float32)
    f4 = df["contacts_NO"].values.astype(np.float32)
    polar = df["polar_contacts"].values.astype(np.float32)
    nonpolar = df["nonpolar_contacts"].values.astype(np.float32)
    f5 = polar / (polar + nonpolar + 1.0)
    f6 = df["wt_sasa"].values.astype(np.float32)
    f7 = df["rin_degree"].values.astype(np.float32)
    f8 = df["min_dna_distance"].values.astype(np.float32)
    return np.column_stack([f1, f2, f3, f4, f5, f6, f7, f8])

Q_raw_tr = extract_env_features(df_pda_tr)
Q_raw_bm = extract_env_features(df_pda_bm)

ENV_COLS = [
    "contact_density", "rsa_complex", "hb_total", "contacts_NO",
    "polar_balance", "wt_sasa", "rin_degree", "min_dna_distance"
]

# Standardize OOF on development
Q_oof = np.zeros_like(Q_raw_tr)
for f in np.unique(folds_tr):
    tr = folds_tr != f
    va = folds_tr == f
    
    mu_q  = Q_raw_tr[tr].mean(axis=0)
    std_q = Q_raw_tr[tr].std(axis=0)
    std_q[std_q < 1e-6] = 1.0
    
    Q_oof[va] = (Q_raw_tr[va] - mu_q) / std_q

# Standardize full train for benchmark
mu_full  = Q_raw_tr.mean(axis=0)
std_full = Q_raw_tr.std(axis=0)
std_full[std_full < 1e-6] = 1.0

Q_tr_full = (Q_raw_tr - mu_full) / std_full
Q_bm_full = (Q_raw_bm - mu_full) / std_full

print("Local Environment Descriptors (q) Built:")
print(f"  Environment Dimensions (K) : {Q_raw_tr.shape[1]} ({', '.join(ENV_COLS)})")
print(f"  Development Samples         : {N_tr}")
print(f"  Benchmark Samples           : {N_bm}")
print(f"  Q_oof Mean                  : {Q_oof.mean():.4f} ± {Q_oof.std():.4f}")

out_npz = OUT / "stage58_mutation_environment.npz"
np.savez_compressed(
    out_npz,
    Q_oof=Q_oof,
    Q_tr_full=Q_tr_full,
    Q_bm_full=Q_bm_full,
    env_cols=ENV_COLS
)
print(f"Written Environment Descriptors → {out_npz}")
