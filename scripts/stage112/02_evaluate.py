"""
Stage 112 — Evaluation Engine (fast, flush-enabled)
Runs 5x5 GroupKFold CV for E0-E8, bootstrap CIs, paired diffs, report.
"""
import sys, os, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

def log(msg):
    print(msg, flush=True)
    sys.stdout.flush()

POOL_PATH    = "artifacts/stage111/STAGE111_REPAIRED_DEDUPLICATED_POOL.parquet"
FEAT_PATH    = "artifacts/stage112/stage112_features.parquet"
CLUSTER_PATH = "artifacts/stage108/stage108_complex_to_cluster_30.csv"
OUT_DIR      = Path("artifacts/stage112")

N_REPEATS     = 5
N_FOLDS       = 5
BOOTSTRAP_N   = 2000
MIN_CPX_SPEAR = 4
RIDGE_ALPHAS  = np.logspace(-3, 4, 20)

# ── Load ──────────────────────────────────────────────────────────────────────
log("Loading data...")
pool     = pd.read_parquet(POOL_PATH)
feat     = pd.read_parquet(FEAT_PATH)
clusters = pd.read_csv(CLUSTER_PATH)

df = pool.merge(feat, on="mut_key", how="left")
df = df.merge(clusters, on="complex_id", how="left")
if "cluster_id_x" in df.columns:
    df = df.rename(columns={"cluster_id_x": "cluster_id"}).drop(columns=["cluster_id_y"], errors="ignore")

y        = df["y_true"].values
groups   = df["cluster_id"].values
complexes= df["complex_id"].values

baseline_cols = [c for c in pool.columns if c not in
                 ["mut_key","complex_id","y_true","source_origin","is_shared","cpx_in_dev","cluster_id"]]
f1_cols = [c for c in feat.columns if c.startswith("f1_")]
f2_cols = [c for c in feat.columns if c.startswith("f2_")]
f3_cols = [c for c in feat.columns if c.startswith("f3_")]
f4_cols = [c for c in feat.columns if c.startswith("f4_")]
f5_cols = [c for c in feat.columns if c.startswith("f5_")]

log(f"N={len(df)}, complexes={df['complex_id'].nunique()}, clusters={df['cluster_id'].nunique()}")
log(f"Baseline={len(baseline_cols)}, F1={len(f1_cols)}, F2={len(f2_cols)}, "
    f"F3={len(f3_cols)}, F4={len(f4_cols)}, F5={len(f5_cols)}")

# ── Metrics ───────────────────────────────────────────────────────────────────
def rel_err(yt, yp):
    sst = np.sum((yt - yt.mean())**2)
    return np.sum((yt - yp)**2) / sst if sst > 0 else np.nan

def wc_spearman(yt, yp, cpx):
    corrs = []
    for c in np.unique(cpx):
        m = cpx == c
        if m.sum() < MIN_CPX_SPEAR:
            continue
        r, _ = spearmanr(yt[m], yp[m])
        if not np.isnan(r):
            corrs.append(r)
    return (float(np.mean(corrs)) if corrs else np.nan), len(corrs)

def bootstrap_ci(yt, yp, cpx, n=BOOTSTRAP_N, seed=42):
    rng = np.random.default_rng(seed)
    uniq = np.unique(cpx)
    re_boot, sp_boot = [], []
    for _ in range(n):
        bc  = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([np.where(cpx == c)[0] for c in bc])
        re_boot.append(rel_err(yt[idx], yp[idx]))
        s, _ = wc_spearman(yt[idx], yp[idx], cpx[idx])
        sp_boot.append(s)
    re_boot = np.array([x for x in re_boot if not np.isnan(x)])
    sp_boot = np.array([x for x in sp_boot if not np.isnan(x)])
    return (float(np.percentile(re_boot, 2.5)), float(np.percentile(re_boot, 97.5)),
            float(np.percentile(sp_boot, 2.5)), float(np.percentile(sp_boot, 97.5)))

# ── CV runner ─────────────────────────────────────────────────────────────────
def run_cv(cols, label, use_lgbm=False):
    log(f"\n  Running CV: {label} ({len(cols)} features)...")
    X_raw = df[cols].values.astype(float)
    oof = np.full(len(y), 0.0)
    counts = np.zeros(len(y), dtype=int)

    for rep in range(N_REPEATS):
        rng  = np.random.default_rng(rep * 1000 + 42)
        perm = rng.permutation(len(y))
        Xs, ys, gs = X_raw[perm], y[perm], groups[perm]
        gkf = GroupKFold(n_splits=N_FOLDS)
        for fold, (tri, vali) in enumerate(gkf.split(Xs, ys, gs)):
            Xtr, Xval = Xs[tri].copy(), Xs[vali].copy()
            ytr = ys[tri]
            # impute NaN with col means
            col_m = np.nanmean(Xtr, axis=0)
            col_m = np.where(np.isnan(col_m), 0.0, col_m)
            Xtr  = np.where(np.isnan(Xtr),  col_m, Xtr)
            Xval = np.where(np.isnan(Xval), col_m, Xval)
            # scale
            sc = StandardScaler()
            Xtr  = sc.fit_transform(Xtr)
            Xval = sc.transform(Xval)
            if not use_lgbm:
                mdl = RidgeCV(alphas=RIDGE_ALPHAS, cv=5)
                mdl.fit(Xtr, ytr)
                pred = mdl.predict(Xval)
            else:
                import lightgbm as lgb
                mdl = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05,
                                        num_leaves=31, min_child_samples=10,
                                        subsample=0.8, colsample_bytree=0.8,
                                        random_state=fold+rep*100, n_jobs=-1, verbose=-1)
                mdl.fit(Xtr, ytr)
                pred = mdl.predict(Xval)
            orig_idx = perm[vali]
            oof[orig_idx]    += pred
            counts[orig_idx] += 1

    oof_pred = np.where(counts > 0, oof / counts, np.nan)
    mask = ~np.isnan(oof_pred)
    yt, yp, ci = y[mask], oof_pred[mask], complexes[mask]
    re = rel_err(yt, yp)
    mae = np.mean(np.abs(yt - yp))
    mad = np.mean(np.abs(yt - yt.mean()))
    sp, n_cpx = wc_spearman(yt, yp, ci)
    re_lo, re_hi, sp_lo, sp_hi = bootstrap_ci(yt, yp, ci)
    log(f"    RelErr={re:.4f} [{re_lo:.4f},{re_hi:.4f}]  "
        f"MAE/MAD={mae/mad:.4f}  WC-Sp={sp:.4f} [{sp_lo:.4f},{sp_hi:.4f}] n_cpx={n_cpx}")
    return oof_pred, dict(label=label, rel_err=re, rel_err_ci_lo=re_lo, rel_err_ci_hi=re_hi,
                          mae=mae, mad=mad, wc_spearman=sp, spear_ci_lo=sp_lo, spear_ci_hi=sp_hi,
                          n_cpx_spear=n_cpx, n=int(mask.sum()))

# ── Experiments ───────────────────────────────────────────────────────────────
results, oof_preds = [], {}

log("\n===== E0: Baseline (71 features) =====")
pred0, r0 = run_cv(baseline_cols, "E0_baseline")
oof_preds["E0"] = pred0; results.append(r0)

blocks = [
    ("E1", "F1_ESM2",        f1_cols),
    ("E2", "F2_Subst",       f2_cols),
    ("E3", "F3_Geometry",    f3_cols),
    ("E4", "F4_Physics",     f4_cols),
    ("E5", "F5_Conservation",f5_cols),
]
for eid, bname, bcols in blocks:
    avail = [c for c in bcols if c in df.columns]
    log(f"\n===== {eid}: Baseline + {bname} ({len(avail)} new) =====")
    pred, r = run_cv(baseline_cols + avail, f"{eid}_{bname}")
    oof_preds[eid] = pred; results.append(r)

# ── Select best blocks ────────────────────────────────────────────────────────
log("\n===== Selecting blocks for E6 =====")
e0_re = r0["rel_err"]
best_extra = []
for eid, bname, bcols in blocks:
    er = next(r for r in results if r["label"].startswith(eid))
    imp = e0_re - er["rel_err"]
    log(f"  {eid}: improvement={imp:+.4f}, CI_hi={er['rel_err_ci_hi']:.4f} vs E0_CI_lo={r0['rel_err_ci_lo']:.4f}")
    if imp > 0:
        best_extra.extend([c for c in bcols if c in df.columns])
        log(f"    -> INCLUDE in E6")

log(f"\n===== E6: Baseline + best blocks ({len(best_extra)} extra) =====")
e6_cols = baseline_cols + best_extra if best_extra else baseline_cols
pred6, r6 = run_cv(e6_cols, "E6_best_combo")
oof_preds["E6"] = pred6; results.append(r6)

log("\n===== E7: New features only =====")
all_new = [c for c in (f1_cols+f2_cols+f3_cols+f4_cols+f5_cols) if c in df.columns]
pred7, r7 = run_cv(all_new, "E7_new_only")
oof_preds["E7"] = pred7; results.append(r7)

log("\n===== E8: LightGBM on E6 features =====")
try:
    import lightgbm
    pred8, r8 = run_cv(e6_cols, "E8_LGBM_E6", use_lgbm=True)
    oof_preds["E8"] = pred8; results.append(r8)
except ImportError:
    log("  LightGBM not available, skipping E8")

# ── Shuffle control ───────────────────────────────────────────────────────────
log("\n===== SHUFFLE control =====")
rng_s = np.random.default_rng(999)
y_shuf = rng_s.permutation(y)
# Temporarily swap y
orig_y = df["y_true"].values.copy()
df["y_true"] = y_shuf
y_tmp = df["y_true"].values
X_s = df[baseline_cols].values.astype(float)
X_s = np.where(np.isnan(X_s), 0.0, X_s)
oof_s = np.full(len(y), 0.0); cnt_s = np.zeros(len(y), dtype=int)
for rep in range(2):  # just 2 repeats for shuffle
    rng2 = np.random.default_rng(rep*1000+99)
    perm = rng2.permutation(len(y))
    Xs, ys, gs = X_s[perm], y_shuf[perm], groups[perm]
    gkf = GroupKFold(n_splits=N_FOLDS)
    for fold, (tri, vali) in enumerate(gkf.split(Xs, ys, gs)):
        sc = StandardScaler(); Xtr=sc.fit_transform(Xs[tri]); Xval=sc.transform(Xs[vali])
        mdl = RidgeCV(alphas=RIDGE_ALPHAS, cv=5); mdl.fit(Xtr, ys[tri])
        oof_s[perm[vali]] += mdl.predict(Xval); cnt_s[perm[vali]] += 1
oof_s = np.where(cnt_s > 0, oof_s/cnt_s, np.nan)
mask_s = ~np.isnan(oof_s)
re_shuf = rel_err(y_shuf[mask_s], oof_s[mask_s])
sp_shuf, _ = wc_spearman(y_shuf[mask_s], oof_s[mask_s], complexes[mask_s])
log(f"  Shuffle control: RelErr={re_shuf:.4f}, WC-Sp={sp_shuf:.4f}")
results.append(dict(label="SHUFFLE_control", rel_err=re_shuf, rel_err_ci_lo=np.nan,
                    rel_err_ci_hi=np.nan, mae=np.nan, mad=np.nan,
                    wc_spearman=sp_shuf, spear_ci_lo=np.nan, spear_ci_hi=np.nan,
                    n_cpx_spear=0, n=int(mask_s.sum())))
df["y_true"] = orig_y  # restore

# ── Paired differences vs E0 ─────────────────────────────────────────────────
log("\n===== Paired differences vs E0 =====")
rng_p = np.random.default_rng(777)
uniq_cpx = np.unique(complexes)
paired_rows = []
for eid, pred in oof_preds.items():
    if eid == "E0":
        continue
    mask = ~(np.isnan(pred) | np.isnan(pred0))
    yt, yp_b, yp_e, ci = y[mask], pred0[mask], pred[mask], complexes[mask]
    diff = rel_err(yt, yp_b) - rel_err(yt, yp_e)
    boot = []
    uniq = np.unique(ci)
    for _ in range(BOOTSTRAP_N):
        bc  = rng_p.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([np.where(ci==c)[0] for c in bc])
        boot.append(rel_err(yt[idx], yp_b[idx]) - rel_err(yt[idx], yp_e[idx]))
    boot = np.array(boot)
    lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    excl = (lo > 0) or (hi < 0)
    log(f"  {eid}: ΔRelErr={diff:+.4f}  CI[{lo:+.4f},{hi:+.4f}]  {'** EXCL ZERO **' if excl else ''}")
    paired_rows.append(dict(experiment=eid, paired_delta_rel_err=diff,
                            paired_ci_lo=lo, paired_ci_hi=hi, excludes_zero=excl))

# ── Stratified ────────────────────────────────────────────────────────────────
log("\n===== Stratified by source =====")
strat_rows = []
for src in ["DEV", "T"]:
    mask_src = df["source_origin"].values == src
    for eid, pred in oof_preds.items():
        m = mask_src & ~np.isnan(pred)
        if m.sum() < 10:
            continue
        re = rel_err(y[m], pred[m])
        sp, nc = wc_spearman(y[m], pred[m], complexes[m])
        strat_rows.append(dict(source=src, experiment=eid, n=int(m.sum()),
                               rel_err=re, wc_spearman=sp))
strat_df = pd.DataFrame(strat_rows)
log(strat_df.to_string(index=False))

# ── Save ──────────────────────────────────────────────────────────────────────
res_df  = pd.DataFrame(results)
pair_df = pd.DataFrame(paired_rows)
res_df.to_csv(OUT_DIR / "stage112_cv_results.csv", index=False)
pair_df.to_csv(OUT_DIR / "stage112_paired_differences.csv", index=False)
strat_df.to_csv(OUT_DIR / "stage112_stratified.csv", index=False)

oof_df = pd.DataFrame({"mut_key": df["mut_key"], "y_true": y,
                        "complex_id": complexes, "source": df["source_origin"]})
for eid, pred in oof_preds.items():
    oof_df[f"pred_{eid}"] = pred
oof_df.to_parquet(OUT_DIR / "stage112_oof_predictions.parquet", index=False)

# ── Summary ───────────────────────────────────────────────────────────────────
log("\n" + "="*70)
log("SUMMARY TABLE")
log("="*70)
cols_show = ["label","rel_err","rel_err_ci_lo","rel_err_ci_hi","wc_spearman","spear_ci_lo","spear_ci_hi"]
log(res_df[cols_show].to_string(index=False))

log("\nDone. All results saved to artifacts/stage112/")
