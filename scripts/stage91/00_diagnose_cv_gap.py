"""
Stage 91 Pre-analysis: Diagnose the systematic CV → Benchmark pessimism gap.

The CV consistently shows ~900 improvement but benchmark shows ~300 degradation.
This 1200-unit gap cannot be noise. This script diagnoses WHY.

Hypotheses:
H1: cluster_70 grouping is not strict enough — some complexes leak across folds
H2: P* residuals contain source/database bias that HGB overfits
H3: Benchmark has systematically more distant sequences than ANY CV fold
H4: Stage 76 already extracts all generalizable physics; P* residuals = noise
"""
import numpy as np, pandas as pd, json
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor

pstar  = pd.read_csv("results/stage88/STAGE88_PSTAR_POOL.csv")
s76_bm = pd.read_csv("results/stage76/STAGE76_PREDICTIONS.csv")

# Stage 90 OOF features already computed
pstar_sf = pd.read_csv("results/stage90/STAGE90_STRUCT_FEATURES_PSTAR.csv")
bm_sf    = pd.read_csv("results/stage90/STAGE90_STRUCT_FEATURES_BENCHMARK_v2.csv")

seq_cols = ['seq_blosum62','seq_grantham','seq_delta_hydro',
            'seq_pssm_wt','seq_pssm_diff','seq_embedding_norm','seq_dna_context_weight']
struct_cols = ['dna_contact_count','dna_min_dist','prot_packing','burial_frac',
               'ca_bfactor','is_dna_interface','ss_helix','ss_sheet','ss_coil',
               'delta_vol','delta_kd','delta_chg','dna_weight',
               'delta_kd_burial','delta_kd_exposure','delta_chg_dna',
               'delta_vol_packing','dna_contact_x_dvol','dna_contact_x_dkd','dna_contact_x_dchg']

s84_bm = pd.read_csv("results/stage84/STAGE84_SEQUENCE_FEATURES.csv")
s84_bm = s84_bm[s84_bm['split']=='benchmark'].reset_index(drop=True)
for sc in seq_cols:
    bm_sf[sc] = s84_bm[sc].values
    
s84_p  = pd.read_csv("results/stage84/STAGE84_SEQUENCE_FEATURES.csv").set_index('mutation_key')
for sc in seq_cols:
    pstar_sf[sc] = [float(s84_p.loc[k,sc]) if k in s84_p.index else 0.0
                    for k in pstar_sf['mutation_key']]

all_cols = ['y_stage76'] + struct_cols + seq_cols
X_pstar = np.nan_to_num(pstar_sf[all_cols].values.astype(float))
X_bm    = np.nan_to_num(bm_sf[all_cols].values.astype(float))
y_true  = pstar_sf['y_target_corrected'].values
y_s76_p = pstar_sf['y_stage76'].values
y_res   = y_true - y_s76_p
g70     = pstar_sf['cluster_70'].values
g30     = pstar_sf['cluster_30'].values

print("="*70)
print("DIAGNOSIS H1: Are complexes leaking across cluster_70 folds?")
print("="*70)
# Check: for each CV fold, how many complexes appear in BOTH train and test?
gkf = GroupKFold(n_splits=5)
leak_count = 0
for fold, (tr, va) in enumerate(gkf.split(X_pstar, y_true, g70)):
    cplx_tr = set(pstar_sf['complex_id'].iloc[tr])
    cplx_va = set(pstar_sf['complex_id'].iloc[va])
    overlap  = cplx_tr & cplx_va
    leak_count += len(overlap)
    print(f"  Fold {fold}: {len(cplx_va)} test complexes, {len(overlap)} also in train (LEAK)")
print(f"  Total leaking complex appearances: {leak_count}")

print()
print("="*70)
print("DIAGNOSIS H2: Per-source bias in P* residuals")
print("="*70)
# Check if there's source metadata in pstar
if 'source' in pstar_sf.columns:
    for src, g in pstar_sf.groupby('source'):
        r = g['y_target_corrected'] - g['y_stage76']
        print(f"  {src}: n={len(g)}, mean_residual={r.mean():.3f}, std={r.std():.3f}")
else:
    # Proxy: check by identity_strata
    for strat, g in pstar_sf.groupby('identity_strata'):
        r = g['y_target_corrected'] - g['y_stage76']
        print(f"  strata={strat}: n={len(g)}, mean_res={r.mean():.3f}, mae={r.abs().mean():.3f}")

print()
print("="*70)
print("DIAGNOSIS H3: Distribution shift — benchmark vs any V30 fold")
print("="*70)
# Check nearest_bench_identity distribution in P*
print("  P* nearest_bench_identity distribution:")
for threshold in [0.10, 0.20, 0.30, 0.50, 0.70, 1.0]:
    frac = (pstar_sf['nearest_bench_identity'] < threshold).mean()
    print(f"    <{threshold:.0%} identity to benchmark: {frac:.2%} of P* mutations")

# In any V30 fold (test set), what fraction is <30% identity to training?
print("\n  In V30 test folds:")
for fold, (tr, va) in enumerate(gkf.split(X_pstar, y_true, g30)):
    p30 = pstar_sf.iloc[va]
    frac_dist = (p30['nearest_bench_identity'] < 0.30).mean()
    print(f"    Fold {fold}: test n={len(va)}, frac <30% id: {frac_dist:.2%}")
print(f"  Benchmark: 96.50% of 976 mutations are <30% identity to training")

print()
print("="*70)
print("DIAGNOSIS H4: What is the OOF performance for <30% stratum ONLY?")
print("="*70)
# Run V30 OOF with HGB and check performance only on <30% identity mutations
gkf5 = GroupKFold(n_splits=5)
oof = np.zeros(len(y_res))
for tr, va in gkf5.split(X_pstar, y_res, g30):
    mdl = HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_depth=4,
        min_samples_leaf=8, l2_regularization=1.0, random_state=42)
    mdl.fit(X_pstar[tr], y_res[tr])
    oof[va] = mdl.predict(X_pstar[va])

cap = 0.7
d = np.clip(oof, -cap, cap)
# Overall V30
sc_all = np.sum((y_true - y_s76_p - d)**2); sb_all = np.sum((y_true - y_s76_p)**2)
print(f"  V30 ΔSSE (all mutations):  {sc_all-sb_all:+.2f}")

# Subset: <30% identity
mask30 = pstar_sf['nearest_bench_identity'].values < 0.30
sc_30 = np.sum((y_true[mask30]-y_s76_p[mask30]-d[mask30])**2)
sb_30 = np.sum((y_true[mask30]-y_s76_p[mask30])**2)
print(f"  V30 ΔSSE (<30% identity only, n={mask30.sum()}): {sc_30-sb_30:+.2f}")

mask_high = pstar_sf['nearest_bench_identity'].values >= 0.30
sc_hi = np.sum((y_true[mask_high]-y_s76_p[mask_high]-d[mask_high])**2)
sb_hi = np.sum((y_true[mask_high]-y_s76_p[mask_high])**2)
print(f"  V30 ΔSSE (≥30% identity,  n={mask_high.sum()}): {sc_hi-sb_hi:+.2f}")

print()
# What if we only train on <30% mutations and test on <30%?
mask30_bool = pstar_sf['nearest_bench_identity'].values < 0.30
X_p30 = X_pstar[mask30_bool]
y_r30 = y_res[mask30_bool]
g30_30 = g30[mask30_bool]
oof30 = np.zeros(len(y_r30))
for tr, va in gkf5.split(X_p30, y_r30, g30_30):
    mdl = HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_depth=4,
        min_samples_leaf=8, l2_regularization=1.0, random_state=42)
    mdl.fit(X_p30[tr], y_r30[tr])
    oof30[va] = mdl.predict(X_p30[va])
sc_only = np.sum((y_true[mask30_bool]-y_s76_p[mask30_bool]-np.clip(oof30,-cap,cap))**2)
sb_only = np.sum((y_true[mask30_bool]-y_s76_p[mask30_bool])**2)
pr_oof30, _ = pearsonr(y_r30, oof30)
print(f"  <30%-only model: V30 ΔSSE={sc_only-sb_only:+.2f}, r={pr_oof30:.3f}")
print(f"  (This is the REALISTIC estimate of benchmark improvement)")

print()
print("="*70)
print("DIAGNOSIS SUMMARY")
print("="*70)
