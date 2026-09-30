"""
Stage 56 — Step 11: Signal orthogonalization.
For each candidate signal, remove projection onto prior signals (within folds).
Measures residual correlation between signals A (b_c), B (delta_i), C (pairwise).
"""
import pandas as pd
import numpy as np
from pathlib import Path

OUT = Path("results/stage56")

# ── Load signals ───────────────────────────────────────────────────────────────
decomp = pd.read_csv(OUT / "stage56_oof_residual_decomposition.csv")
rel_oof = pd.read_csv(OUT / "stage56_relative_residual_oof.csv")

feat    = np.load("results/stage55/stage55_features.npz", allow_pickle=True)
folds_tr = feat["folds_tr"]
cids_tr  = feat["cids_tr"]

b_meta  = np.load(OUT / "stage56_complex_bias_model.npz", allow_pickle=True)
b_hat   = b_meta["b_hat_tr_full"].astype(np.float32)

delta_hat = rel_oof["delta_hat"].values.astype(np.float32)
e_55      = rel_oof["e_55"].values.astype(np.float32)
usable    = rel_oof["usable"].values.astype(bool)

# Build pairwise relational signal (Signal C): operator-graph shrunk estimate
op_df = pd.read_csv(OUT / "stage56_operator_graph.csv")
oof_r = pd.read_csv("results/stage55/stage55_oof_residuals.csv")
op_mu_map = dict(zip(op_df["operator"], op_df["mu_delta_shrunk"]))

# Get operator for each training mutation
oof_r_aligned = oof_r.reset_index(drop=True)
r_hat = np.array([
    op_mu_map.get(str(row["mutation_operator"]), 0.0)
    for _, row in oof_r_aligned.iterrows()
], dtype=np.float32)

# ── Signal correlation matrix ──────────────────────────────────────────────────
us = usable & np.isfinite(delta_hat) & np.isfinite(b_hat) & np.isfinite(r_hat)
print(f"Usable mutations for correlation: {us.sum()}")

signals = {"b_hat (A)": b_hat[us], "delta_hat (B)": delta_hat[us], "r_hat (C)": r_hat[us]}
labels  = list(signals.keys())
vecs    = np.array(list(signals.values()))

corr_matrix = np.corrcoef(vecs)
print("\nSignal Correlation Matrix:")
print(f"{'':20}", end="")
for l in labels: print(f"{l:>20}", end="")
print()
for i, l in enumerate(labels):
    print(f"{l:20}", end="")
    for j in range(len(labels)):
        print(f"{corr_matrix[i,j]:>20.4f}", end="")
    print()

# Correlation with target e_55
print("\nCorrelation with e_55:")
for name, s in signals.items():
    c = float(np.corrcoef(s, e_55[us])[0,1])
    print(f"  {name}: {c:.4f}")

# ── Orthogonalization (within folds) ──────────────────────────────────────────
# Priority: B (delta_hat) > C (r_hat) > A (b_hat)
# Orthogonalize each signal w.r.t. previous ones using fold-only regression

def oof_residualize(signal, predictors, folds):
    """Remove OOF projection of signal onto predictors using fold-only regression."""
    from sklearn.linear_model import Ridge
    orth = signal.copy()
    for fold in np.unique(folds):
        tr = folds != fold
        va = folds == fold
        if tr.sum() < 5 or va.sum() < 1:
            continue
        if len(predictors) == 0:
            break
        X_pr = np.column_stack([p[tr] for p in predictors])
        X_va = np.column_stack([p[va] for p in predictors])
        if np.isnan(X_pr).any() or np.isnan(X_va).any():
            continue
        r = Ridge(alpha=1.0).fit(X_pr, signal[tr])
        orth[va] = signal[va] - r.predict(X_va)
    return orth

delta_orth = delta_hat.copy()
r_orth     = oof_residualize(r_hat, [delta_hat], folds_tr)
b_orth     = oof_residualize(b_hat, [delta_hat, r_hat], folds_tr)

# Correlations after orthogonalization
us2 = us & np.isfinite(delta_orth) & np.isfinite(r_orth) & np.isfinite(b_orth)
orth_signals = {"delta_orth (B⊥)": delta_orth[us2], "r_orth (C⊥)": r_orth[us2], "b_orth (A⊥)": b_orth[us2]}
orth_vecs = np.array(list(orth_signals.values()))

print("\nPost-Orthogonalization Correlation Matrix:")
orth_corr = np.corrcoef(orth_vecs)
orth_labels = list(orth_signals.keys())
print(f"{'':20}", end="")
for l in orth_labels: print(f"{l:>20}", end="")
print()
for i, l in enumerate(orth_labels):
    print(f"{l:20}", end="")
    for j in range(len(orth_labels)):
        print(f"{orth_corr[i,j]:>20.4f}", end="")
    print()

print("\nPost-Orth correlation with e_55:")
for name, s in orth_signals.items():
    c = float(np.corrcoef(s, e_55[us2])[0,1])
    print(f"  {name}: {c:.4f}")

# Save correlation info
corr_records = []
for i, li in enumerate(labels):
    for j, lj in enumerate(labels):
        corr_records.append({"signal_i": li, "signal_j": lj, "pearson_r": corr_matrix[i,j]})
corr_df = pd.DataFrame(corr_records)
corr_df.to_csv(OUT / "stage56_signal_correlation.csv", index=False)

# Save orthogonalized signals
np.savez_compressed(
    OUT / "stage56_orthogonal_signals.npz",
    delta_hat   = delta_hat,
    r_hat       = r_hat,
    b_hat       = b_hat,
    delta_orth  = delta_orth,
    r_orth      = r_orth,
    b_orth      = b_orth,
    usable      = usable,
    e_55        = e_55,
    folds_tr    = folds_tr,
    cids_tr     = cids_tr.astype(str),
)
print(f"\nWritten → {OUT / 'stage56_signal_correlation.csv'}")
print(f"Written → {OUT / 'stage56_orthogonal_signals.npz'}")
