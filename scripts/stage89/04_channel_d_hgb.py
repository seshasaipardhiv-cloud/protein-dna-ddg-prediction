"""
Stage 89 - Script 04: Channel D — Gradient-Boosted Residual Meta-Model
=======================================================================
Channels A, B, C target the cross-complex bias. Channel D is a second-layer
meta-model that takes Stage 76 predictions plus all engineered features
(mutation-type, sequence physics, position context, S76 confidence scores)
and learns a direct residual corrector using gradient-boosting — the
strongest single-model baseline that does not use benchmark labels.

Key safeguards:
- Never sees benchmark labels.
- Evaluated under cluster-grouped V30 / V70 GroupKFold.
- Correction is bounded by a shrinkage factor (learned cap).
- Default behavior defers to Stage 76 if the channel does not pass gates.

Outputs:
  results/stage89/STAGE89_CHANNEL_D_OOF.csv
  results/stage89/STAGE89_CHANNEL_D.json
"""
import os, json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold

# Physicochemical constants
KD = {'A':1.8,'R':-4.5,'N':-3.5,'D':-3.5,'C':2.5,'Q':-3.5,'E':-3.5,'G':-0.4,
      'H':-3.2,'I':4.5,'L':3.8,'K':-3.9,'M':1.9,'F':2.8,'P':-1.6,'S':-0.8,
      'T':-0.7,'W':-0.9,'Y':-1.3,'V':4.2}
MW  = {'A':89,'R':174,'N':132,'D':133,'C':121,'Q':146,'E':147,'G':75,'H':155,
       'I':131,'L':131,'K':146,'M':149,'F':165,'P':115,'S':105,'T':119,'W':204,
       'Y':181,'V':117}
BLOSUM62_DIAG = {'A':4,'R':-1,'N':-2,'D':-2,'C':0,'Q':-1,'E':-1,'G':0,'H':-2,
                 'I':-1,'L':-1,'K':-1,'M':-1,'F':-2,'P':-1,'S':1,'T':0,'W':-3,
                 'Y':-2,'V':0}

def build_features(pstar, s84_indexed):
    feats = []
    for _, r in pstar.iterrows():
        wt  = str(r['wt_entity'])
        mut = str(r['mut_entity'])
        is_dna = int(r['mutation_type'] == 'dna')

        # Stage 76 prediction features
        y_s76  = float(r['y_stage76'])
        conf   = float(r.get('unified_confidence', 0.5) or 0.5)
        bot    = float(r.get('composite_bottleneck', 0.0) or 0.0)

        # Physicochemical
        kd_wt  = KD.get(wt, 0)
        kd_mut = KD.get(mut, 0)
        mw_wt  = MW.get(wt, 100)
        mw_mut = MW.get(mut, 100)

        # Sequence context
        mk = r['mutation_key']
        if mk in s84_indexed.index:
            sr = s84_indexed.loc[mk]
            blosum = float(sr['seq_blosum62'])
            gran   = float(sr['seq_grantham'])
            dhydro = float(sr['seq_delta_hydro'])
            pssm_w = float(sr['seq_pssm_wt'])
            pssm_d = float(sr['seq_pssm_diff'])
            embnrm = float(sr['seq_embedding_norm'])
            dna_ct = float(sr['seq_dna_context_weight'])
        else:
            blosum=gran=dhydro=pssm_w=pssm_d=embnrm=dna_ct=0.0

        fv = [
            y_s76, y_s76**2, abs(y_s76),
            is_dna, 1-is_dna,
            kd_wt, kd_mut, kd_mut-kd_wt, abs(kd_mut-kd_wt),
            mw_wt, mw_mut, mw_mut-mw_wt,
            float(wt in 'RKHDE'), float(mut in 'RKHDE'),
            float((wt in 'RKHDE') != (mut in 'RKHDE')),
            float(wt in 'VILMFWY'), float(mut in 'VILMFWY'),
            float(wt in 'GP'), float(mut in 'GP'),
            float(wt in 'STNQHCY'), float(mut in 'STNQHCY'),
            float(wt == mut),
            BLOSUM62_DIAG.get(wt, 0), BLOSUM62_DIAG.get(mut, 0),
            kd_wt * kd_mut,
            abs(kd_mut - kd_wt)**2,
            blosum, gran, dhydro, pssm_w, pssm_d, embnrm, dna_ct,
            # cross-features
            y_s76 * blosum, y_s76 * pssm_d,
            y_s76 * (kd_mut - kd_wt),
        ]
        feats.append(fv)
    return np.array(feats, dtype=float)

def main():
    print("="*80)
    print("STAGE 89: CHANNEL D — GRADIENT-BOOSTED RESIDUAL META-MODEL")
    print("="*80)
    os.makedirs("results/stage89", exist_ok=True)

    pstar = pd.read_csv("results/stage88/STAGE88_PSTAR_POOL.csv")
    # Merge in S76 confidence/bottleneck if available
    try:
        s76_train = pd.read_csv("results/stage76/STAGE76_TRAIN_OOF.csv")
        conf_map = dict(zip(s76_train['mutation_key'],
                            s76_train['unified_confidence'])) if 'unified_confidence' in s76_train.columns else {}
        bot_map  = dict(zip(s76_train['mutation_key'],
                            s76_train['composite_bottleneck'])) if 'composite_bottleneck' in s76_train.columns else {}
    except Exception:
        conf_map, bot_map = {}, {}
    pstar['unified_confidence']   = pstar['mutation_key'].map(conf_map).fillna(0.5)
    pstar['composite_bottleneck'] = pstar['mutation_key'].map(bot_map).fillna(0.0)

    s84 = pd.read_csv("results/stage84/STAGE84_SEQUENCE_FEATURES.csv").set_index('mutation_key')

    print("  Building feature matrix...")
    X = build_features(pstar, s84)
    y_true = pstar['y_target_corrected'].values
    y_s76  = pstar['y_stage76'].values
    y_res  = y_true - y_s76
    g70 = pstar['cluster_70'].values
    g30 = pstar['cluster_30'].values
    print(f"  Features: {X.shape[1]}, Mutations: {X.shape[0]}")

    # -------------------------------------------------------------------------
    # Cross-validated OOF with HistGradientBoosting
    # -------------------------------------------------------------------------
    def cv_hgb_oof(X, y, groups, n_splits=5, label='V70'):
        gkf = GroupKFold(n_splits=n_splits)
        oof = np.zeros(len(y))
        for tr, va in gkf.split(X, y, groups):
            mdl = HistGradientBoostingRegressor(
                max_iter=300, learning_rate=0.05, max_depth=4,
                min_samples_leaf=10, l2_regularization=1.0,
                random_state=42)
            mdl.fit(X[tr], y[tr])
            oof[va] = mdl.predict(X[va])
        return oof

    print("  Running V70 GroupKFold OOF...")
    oof_d_70 = cv_hgb_oof(X, y_res, g70, label='V70')
    print("  Running V30 GroupKFold OOF...")
    oof_d_30 = cv_hgb_oof(X, y_res, g30, label='V30')

    pr70, _ = pearsonr(y_res, oof_d_70)
    pr30, _ = pearsonr(y_res, oof_d_30)
    print(f"  Residual prediction: V70 r={pr70:.3f}, V30 r={pr30:.3f}")

    # -------------------------------------------------------------------------
    # Calibrated shrinkage — find cap that minimises V70 CV SSE
    # -------------------------------------------------------------------------
    best_dsse_70, best_cap = np.inf, 0.3
    for cap in [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]:
        d70c = np.clip(oof_d_70, -cap, cap)
        gkf = GroupKFold(n_splits=5)
        sc, sb = 0, 0
        for _, va in gkf.split(d70c, y_true, g70):
            sc += np.sum((y_true[va] - y_s76[va] - d70c[va])**2)
            sb += np.sum((y_true[va] - y_s76[va])**2)
        dsse = float(sc - sb)
        print(f"    cap={cap:.2f}: V70 ΔSSE={dsse:+.2f}")
        if dsse < best_dsse_70:
            best_dsse_70 = dsse
            best_cap = cap

    print(f"  Best cap: {best_cap} (V70 ΔSSE={best_dsse_70:+.2f})")
    d70_best = np.clip(oof_d_70, -best_cap, best_cap)
    d30_best = np.clip(oof_d_30, -best_cap, best_cap)

    gkf = GroupKFold(n_splits=5)
    sc30, sb30 = 0, 0
    for _, va in gkf.split(d30_best, y_true, g30):
        sc30 += np.sum((y_true[va] - y_s76[va] - d30_best[va])**2)
        sb30 += np.sum((y_true[va] - y_s76[va])**2)
    dsse_30 = float(sc30 - sb30)
    print(f"  V30 ΔSSE at best cap: {dsse_30:+.2f}")

    # Bootstrap CI
    unique_c70 = np.unique(g70)
    c70_idx = {c: np.where(g70==c)[0] for c in unique_c70}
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
    print(f"  Bootstrap 95% CI: [{ci_lo:+.2f}, {ci_hi:+.2f}]")

    status = "QUALIFIED" if (ci_hi < 0 and dsse_30 <= 0) else \
             ("DEFER_V30" if dsse_30 > 0 else "DEFER_CI")
    print(f"  Status: {status}")

    out = pstar[['mutation_key','complex_id','cluster_70','cluster_30',
                 'y_target_corrected','y_stage76']].copy()
    out['delta_d_70'] = d70_best
    out['delta_d_30'] = d30_best
    out['oof_pred_70'] = oof_d_70
    out['oof_pred_30'] = oof_d_30
    out.to_csv("results/stage89/STAGE89_CHANNEL_D_OOF.csv", index=False)

    result = dict(
        stage=89, channel='D_hgb_meta_model',
        residual_pred_pearson_v70=float(pr70),
        residual_pred_pearson_v30=float(pr30),
        best_cap=best_cap,
        dsse_v70=best_dsse_70, dsse_v30=dsse_30,
        ci_95=[ci_lo, ci_hi],
        status=status
    )
    with open("results/stage89/STAGE89_CHANNEL_D.json","w") as f:
        json.dump(result, f, indent=2)
    print("  Saved: results/stage89/STAGE89_CHANNEL_D.json")
    print("="*80)

if __name__ == '__main__':
    main()
