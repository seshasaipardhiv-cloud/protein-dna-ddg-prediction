"""
Stage 89 - Script 03: Channel C — Per-Complex Rank Calibration + Global Intercept
===================================================================================
Key insight: Stage 76 has good within-complex ranking (mean Spearman ρ = 0.50)
but systematic cross-complex bias (complex mean residual std = 0.77 kcal/mol).

Per-complex rank calibration:
  For each complex in V_train_fold, compute Stage 76's mean prediction bias
  (mean(y_pred - y_true)), then build a model to PREDICT this bias for
  unseen complexes from complex-level aggregates of the existing sequence
  features (no mutation-level labels used).

Additionally, this channel tries a global shift (learned single intercept
per fold) and the combination.

Outputs:
  results/stage89/STAGE89_CHANNEL_C_OOF.csv
  results/stage89/STAGE89_CHANNEL_C.json
"""
import os, json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.linear_model import RidgeCV, LassoCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold

def main():
    print("="*80)
    print("STAGE 89: CHANNEL C — PER-COMPLEX INTERCEPT PREDICTION + GLOBAL SHIFT")
    print("="*80)
    os.makedirs("results/stage89", exist_ok=True)

    pstar = pd.read_csv("results/stage88/STAGE88_PSTAR_POOL.csv")
    s84   = pd.read_csv("results/stage84/STAGE84_SEQUENCE_FEATURES.csv")
    s84   = s84.set_index('mutation_key')

    pstar['residual'] = pstar['y_target_corrected'] - pstar['y_stage76']

    # -------------------------------------------------------------------------
    # 1. Build complex-level aggregate features from mutation-level features
    # -------------------------------------------------------------------------
    # Sequence features per mutation, aggregated to complex level
    feat_names = ['seq_blosum62','seq_grantham','seq_delta_hydro',
                  'seq_pssm_wt','seq_pssm_diff','seq_embedding_norm',
                  'seq_dna_context_weight']

    mut_feats = []
    for mk in pstar['mutation_key']:
        if mk in s84.index:
            mut_feats.append(s84.loc[mk, feat_names].values)
        else:
            mut_feats.append(np.zeros(len(feat_names)))
    pstar[feat_names] = np.array(mut_feats)

    # Aggregate to complex level
    grp = pstar.groupby('complex_id')
    cplx_df = grp.agg(
        bias_target   = ('residual', 'mean'),
        n             = ('complex_id', 'count'),
        cluster_70    = ('cluster_70', 'first'),
        cluster_30    = ('cluster_30', 'first'),
        y_s76_mean    = ('y_stage76', 'mean'),
        y_s76_std     = ('y_stage76', 'std'),
        y_s76_min     = ('y_stage76', 'min'),
        y_s76_max     = ('y_stage76', 'max'),
        frac_dna      = ('mutation_type', lambda x: (x=='dna').mean()),
    ).reset_index()

    # Sequence feature aggregates (mean + std per complex)
    for fn in feat_names:
        cplx_df[f'{fn}_mean'] = grp[fn].mean().values
        cplx_df[f'{fn}_std']  = grp[fn].std().fillna(0).values

    feat_cols = ['n','y_s76_mean','y_s76_std','y_s76_min','y_s76_max','frac_dna'] + \
                [f'{fn}_mean' for fn in feat_names] + \
                [f'{fn}_std' for fn in feat_names]
    X_cplx = cplx_df[feat_cols].fillna(0).values.astype(float)
    y_cplx = cplx_df['bias_target'].values
    g70 = cplx_df['cluster_70'].values
    g30 = cplx_df['cluster_30'].values

    # -------------------------------------------------------------------------
    # 2. Cross-validated complex-level intercept prediction
    # -------------------------------------------------------------------------
    def cv_complex_bias(X, y, groups, n_splits=5):
        gkf = GroupKFold(n_splits=n_splits)
        oof = np.zeros(len(y))
        for tr, va in gkf.split(X, y, groups):
            pipe = Pipeline([('sc', StandardScaler()),
                             ('mdl', RidgeCV(alphas=[0.1,1,10,100,1000,10000]))])
            pipe.fit(X[tr], y[tr])
            oof[va] = pipe.predict(X[va])
        return oof

    oof70_c = cv_complex_bias(X_cplx, y_cplx, g70)
    oof30_c = cv_complex_bias(X_cplx, y_cplx, g30)
    r70, _ = pearsonr(y_cplx, oof70_c)
    r30, _ = pearsonr(y_cplx, oof30_c)
    print(f"  Complex intercept prediction: V70 r={r70:.3f}, V30 r={r30:.3f}")

    # Join back to mutations
    cplx_df['oof_intercept_70'] = oof70_c
    cplx_df['oof_intercept_30'] = oof30_c
    pstar2 = pstar.merge(cplx_df[['complex_id','oof_intercept_70','oof_intercept_30']],
                         on='complex_id', how='left')
    pstar2[['oof_intercept_70','oof_intercept_30']] = \
        pstar2[['oof_intercept_70','oof_intercept_30']].fillna(0)

    # Cap correction
    CAP = 0.5
    pstar2['delta_c_70'] = np.clip(pstar2['oof_intercept_70'], -CAP, CAP)
    pstar2['delta_c_30'] = np.clip(pstar2['oof_intercept_30'], -CAP, CAP)

    y_true = pstar2['y_target_corrected'].values
    y_s76  = pstar2['y_stage76'].values

    # -------------------------------------------------------------------------
    # 3. Also try: V70 fold-wise global intercept (mean training residual)
    # -------------------------------------------------------------------------
    def cv_global_shift(groups, n_splits=5):
        gkf = GroupKFold(n_splits=n_splits)
        shifts = np.zeros(len(groups))
        for tr, va in gkf.split(np.zeros(len(y_true)), y_true, groups):
            global_shift = np.mean(y_true[tr] - y_s76[tr])
            shifts[va] = global_shift
        return shifts

    shift_70 = cv_global_shift(pstar2['cluster_70'].values)
    shift_30 = cv_global_shift(pstar2['cluster_30'].values)
    shift_70_capped = np.clip(shift_70, -CAP, CAP)
    shift_30_capped = np.clip(shift_30, -CAP, CAP)

    # -------------------------------------------------------------------------
    # 4. Evaluate all variants
    # -------------------------------------------------------------------------
    def compute_dsse(delta, groups, n_splits=5):
        gkf = GroupKFold(n_splits=n_splits)
        sc, sb = 0, 0
        for _, va in gkf.split(delta, y_true, groups):
            sc += np.sum((y_true[va] - y_s76[va] - delta[va])**2)
            sb += np.sum((y_true[va] - y_s76[va])**2)
        return float(sc - sb)

    g70m = pstar2['cluster_70'].values
    g30m = pstar2['cluster_30'].values
    results_table = []
    for label, d70, d30 in [
        ("complex_intercept", pstar2['delta_c_70'].values, pstar2['delta_c_30'].values),
        ("global_shift",      shift_70_capped, shift_30_capped),
        ("combined",          np.clip(pstar2['delta_c_70'].values + shift_70_capped, -CAP, CAP),
                              np.clip(pstar2['delta_c_30'].values + shift_30_capped, -CAP, CAP)),
    ]:
        dv70 = compute_dsse(d70, g70m)
        dv30 = compute_dsse(d30, g30m)
        results_table.append(dict(label=label, dsse_v70=dv70, dsse_v30=dv30))
        print(f"  {label}: V70 ΔSSE={dv70:+.2f}, V30 ΔSSE={dv30:+.2f}")

    # Pick best non-degrading configuration
    best = min(results_table, key=lambda r: r['dsse_v70'])
    print(f"\n  Best variant: {best['label']}")

    # Use the best delta arrays for bootstrap
    if best['label'] == 'complex_intercept':
        d70_best, d30_best = pstar2['delta_c_70'].values, pstar2['delta_c_30'].values
    elif best['label'] == 'global_shift':
        d70_best, d30_best = shift_70_capped, shift_30_capped
    else:
        d70_best = np.clip(pstar2['delta_c_70'].values + shift_70_capped, -CAP, CAP)
        d30_best = np.clip(pstar2['delta_c_30'].values + shift_30_capped, -CAP, CAP)

    # Bootstrap CI
    unique_c70 = np.unique(g70m)
    c70_idx = {c: np.where(g70m == c)[0] for c in unique_c70}
    res_base = y_true - y_s76
    res_corr = y_true - y_s76 - d70_best
    boot_dsse = []
    np.random.seed(42)
    for _ in range(2000):
        csamp = np.random.choice(unique_c70, size=len(unique_c70), replace=True)
        idx = np.concatenate([c70_idx[c] for c in csamp])
        boot_dsse.append(float(np.sum(res_corr[idx]**2) - np.sum(res_base[idx]**2)))
    ci_lo = float(np.percentile(boot_dsse, 2.5))
    ci_hi = float(np.percentile(boot_dsse, 97.5))
    print(f"  Bootstrap 95% CI (V70 ΔSSE best): [{ci_lo:+.2f}, {ci_hi:+.2f}]")

    dsse_70_best = best['dsse_v70']
    dsse_30_best = best['dsse_v30']
    status = "QUALIFIED" if (ci_hi < 0 and dsse_30_best <= 0) else \
             ("DEFER_V30" if dsse_30_best > 0 else "DEFER_CI")
    print(f"  Status: {status}")

    # Save
    pstar2['delta_c_70_best'] = d70_best
    pstar2['delta_c_30_best'] = d30_best
    pstar2[['mutation_key','complex_id','cluster_70','cluster_30',
            'delta_c_70_best','delta_c_30_best',
            'oof_intercept_70','oof_intercept_30']].to_csv(
        "results/stage89/STAGE89_CHANNEL_C_OOF.csv", index=False)

    result = dict(
        stage=89, channel='C_intercept_calibration',
        bias_pred_pearson_v70=float(r70),
        bias_pred_pearson_v30=float(r30),
        variants=results_table, best_variant=best['label'],
        cap=CAP,
        dsse_v70=dsse_70_best, dsse_v30=dsse_30_best,
        ci_95=[ci_lo, ci_hi],
        status=status
    )
    with open("results/stage89/STAGE89_CHANNEL_C.json","w") as f:
        json.dump(result, f, indent=2)
    print("  Saved: results/stage89/STAGE89_CHANNEL_C.json")
    print("="*80)

if __name__ == '__main__':
    main()
