"""
Stage 89 - Script 01: Channel A — Complex-Level Bias Calibration
=================================================================
The Stage 76 benchmark has a per-complex mean residual bias with std=0.77
kcal/mol. If these biases can be predicted from complex-level sequence and
physicochemical features (no mutation labels), removing them could reduce
SSE by up to 249 kcal^2 (R^2 improvement from 0.30 -> 0.47 upper bound).

This script:
1. Extracts complex-level features from RCSB cache + sequence stats.
2. Computes P* complex-level biases (target: mean Stage 76 residual per complex).
3. Trains a cross-validated bias predictor (RandomForest + Ridge stacking)
   under cluster-grouped V30 and V70.
4. Applies predicted bias correction on P* mutations as a per-complex offset.
5. Reports V30 / V70 Delta-SSE with 2,000 bootstrap CIs.
Outputs:
  results/stage89/STAGE89_CHANNEL_A_COMPLEX_FEATURES.csv
  results/stage89/STAGE89_CHANNEL_A_OOF.csv
  results/stage89/STAGE89_CHANNEL_A.json
"""
import os, sys, json, glob, itertools
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold

STANDARD_AA = set(['ALA','ARG','ASN','ASP','CYS','GLN','GLU','GLY','HIS','ILE',
                   'LEU','LYS','MET','PHE','PRO','SER','THR','TRP','TYR','VAL'])
AA_CHARGE = {'R':1,'K':1,'H':0.5,'D':-1,'E':-1}
AA_HYDRO  = {'A':1.8,'V':4.2,'I':4.5,'L':3.8,'M':1.9,'F':2.8,'W':-0.9,'P':-1.6,
             'G':-0.4,'S':-0.8,'T':-0.7,'C':2.5,'Y':-1.3,'H':-3.2,'D':-3.5,
             'E':-3.5,'N':-3.5,'Q':-3.5,'K':-3.9,'R':-4.5}
AA_SIZE   = {'A':89,'R':174,'N':132,'D':133,'C':121,'Q':146,'E':147,'G':75,'H':155,
             'I':131,'L':131,'K':146,'M':149,'F':165,'P':115,'S':105,'T':119,'W':204,
             'Y':181,'V':117}

def seq_features(seq):
    """Compute physicochemical features from an amino-acid sequence string."""
    if not seq:
        return {k: 0.0 for k in ['seq_len','net_charge','mean_hydro','frac_charged',
                                   'frac_aromatic','frac_polar','frac_gly_pro','entropy']}
    from collections import Counter
    n = len(seq)
    charge = sum(AA_CHARGE.get(a, 0) for a in seq)
    hydro  = sum(AA_HYDRO.get(a, 0) for a in seq) / n
    counts = Counter(seq)
    probs  = np.array([counts[a]/n for a in counts])
    ent    = float(-np.sum(probs * np.log(probs + 1e-9)))
    return {
        'seq_len': n,
        'net_charge': charge / n,
        'mean_hydro': hydro,
        'frac_charged': sum(a in 'RKHDE' for a in seq) / n,
        'frac_aromatic': sum(a in 'FWY' for a in seq) / n,
        'frac_polar': sum(a in 'STNQ' for a in seq) / n,
        'frac_gly_pro': sum(a in 'GP' for a in seq) / n,
        'entropy': ent
    }

def main():
    print("="*80)
    print("STAGE 89: CHANNEL A — COMPLEX-LEVEL BIAS CALIBRATION")
    print("="*80)
    os.makedirs("results/stage89", exist_ok=True)

    # -------------------------------------------------------------------------
    # 1. Load P* pool + Stage 76 predictions
    # -------------------------------------------------------------------------
    pstar = pd.read_csv("results/stage88/STAGE88_PSTAR_POOL.csv")
    print(f"  P* pool: {len(pstar)} mutations, {pstar['complex_id'].nunique()} complexes")

    # Compute per-complex bias (target for bias predictor)
    pstar['residual_corrected'] = pstar['y_target_corrected'] - pstar['y_stage76']
    cplx_meta = pstar.groupby('complex_id').agg(
        bias_target=('residual_corrected', 'mean'),
        n_muts=('complex_id', 'count'),
        cluster_30=('cluster_30', 'first'),
        cluster_70=('cluster_70', 'first'),
        pdb_id=('pdb_id', 'first'),
        chain_id=('chain_id', 'first'),
        mutation_type=('mutation_type', lambda x: (x=='protein').mean())
    ).reset_index()
    print(f"  Complex-level bias std: {cplx_meta['bias_target'].std():.4f} kcal/mol")

    # -------------------------------------------------------------------------
    # 2. Extract complex-level sequence features
    # -------------------------------------------------------------------------
    rcsb = {}
    if os.path.exists('data/temp/rcsb_metadata_cache.json'):
        rcsb = json.load(open('data/temp/rcsb_metadata_cache.json'))
    pdb_files = {os.path.basename(f).split('.')[0].upper(): f
                 for f in glob.glob('**/*.pdb', recursive=True)
                 if len(os.path.basename(f).split('.')[0]) == 4}
    parser = PDBParser(QUIET=True)

    chain_seqs = {}
    for pdb, grp in pstar.groupby('pdb_id'):
        pdb_u = pdb.upper()
        entry = rcsb.get(pdb_u) or rcsb.get(pdb_u.lower()) or {}
        if entry.get('chains'):
            for ch, info in entry['chains'].items():
                if 'polypeptide' in info.get('type','') and info.get('seq'):
                    chain_seqs[f"{pdb_u}_{ch.upper()}"] = info['seq']
        if pdb_u in pdb_files and not any(k.startswith(pdb_u+'_') for k in chain_seqs):
            try:
                struct = parser.get_structure(pdb_u, pdb_files[pdb_u])
                for model in struct:
                    for chain in model:
                        s = ''.join(seq1(r.get_resname()) for r in chain
                                    if r.id[0]==' ' and r.get_resname() in STANDARD_AA)
                        if s:
                            chain_seqs[f"{pdb_u}_{chain.id.upper()}"] = s
                    break
            except Exception:
                pass

    feat_rows = []
    for _, row in cplx_meta.iterrows():
        cid = row['complex_id']
        pdb_u = str(row['pdb_id']).upper()
        ch    = str(row['chain_id']).strip().upper()
        seq   = chain_seqs.get(f"{pdb_u}_{ch}", '')
        sf = seq_features(seq)
        # RCSB metadata
        entry = rcsb.get(pdb_u) or rcsb.get(pdb_u.lower()) or {}
        resolution = float(entry.get('resolution', 2.5) or 2.5)
        n_chains   = len(entry.get('chains', {})) or 1
        feat_rows.append({
            'complex_id': cid,
            'n_muts': row['n_muts'],
            'frac_protein': row['mutation_type'],
            'resolution': resolution,
            'n_chains': n_chains,
            **{f"cplx_{k}": v for k, v in sf.items()}
        })

    df_feat = pd.DataFrame(feat_rows)
    df_cplx = cplx_meta.merge(df_feat, on='complex_id')
    feat_cols = [c for c in df_feat.columns if c not in ('complex_id', 'n_muts')]
    feat_cols = ['n_muts'] + feat_cols  # include n_muts from cplx_meta
    # n_muts comes from cplx_meta, not df_feat - use df_cplx which has both
    feat_cols = [c for c in df_cplx.columns
                 if c not in ('complex_id','bias_target','cluster_70','cluster_30',
                               'pdb_id','chain_id','mutation_type','frac_protein')]
    print(f"  Complex-level features: {len(feat_cols)}")

    # -------------------------------------------------------------------------
    # 3. Cross-validated bias prediction — V70 and V30
    # -------------------------------------------------------------------------
    X = df_cplx[feat_cols].fillna(0).values.astype(float)
    y = df_cplx['bias_target'].values
    groups_70 = df_cplx['cluster_70'].values
    groups_30 = df_cplx['cluster_30'].values

    def cv_bias_predict(X, y, groups, n_splits=5, label='V70'):
        gkf = GroupKFold(n_splits=n_splits)
        oof_pred = np.zeros(len(y))
        for tr, va in gkf.split(X, y, groups):
            Xtr, ytr = X[tr], y[tr]
            Xva = X[va]
            # Ridge
            pipe = Pipeline([('sc', StandardScaler()),
                             ('mdl', RidgeCV(alphas=[0.1,1,10,100,1000]))])
            pipe.fit(Xtr, ytr)
            oof_pred[va] = pipe.predict(Xva)
        return oof_pred

    oof_70 = cv_bias_predict(X, y, groups_70, label='V70')
    oof_30 = cv_bias_predict(X, y, groups_30, label='V30')
    pr_70, _ = pearsonr(y, oof_70)
    pr_30, _ = pearsonr(y, oof_30)
    print(f"  Complex bias prediction: V70 r={pr_70:.3f}, V30 r={pr_30:.3f}")

    # Store complex-level OOF predictions
    df_cplx['oof_bias_70'] = oof_70
    df_cplx['oof_bias_30'] = oof_30
    df_cplx.to_csv("results/stage89/STAGE89_CHANNEL_A_COMPLEX_FEATURES.csv", index=False)

    # -------------------------------------------------------------------------
    # 4. Apply complex-level bias correction to P* mutations (OOF, capped)
    # -------------------------------------------------------------------------
    # Join complex-level OOF prediction back to mutations
    pstar2 = pstar.merge(df_cplx[['complex_id','oof_bias_70','oof_bias_30',
                                   'bias_target']], on='complex_id', how='left')
    pstar2['oof_bias_70'] = pstar2['oof_bias_70'].fillna(0)
    pstar2['oof_bias_30'] = pstar2['oof_bias_30'].fillna(0)

    CAP = 0.5  # cap correction to ±0.5 kcal/mol per mutation
    pstar2['delta_a_70'] = np.clip(pstar2['oof_bias_70'], -CAP, CAP)
    pstar2['delta_a_30'] = np.clip(pstar2['oof_bias_30'], -CAP, CAP)

    y_true = pstar2['y_target_corrected'].values
    y_s76  = pstar2['y_stage76'].values
    sse_base = float(np.sum((y_true - y_s76)**2))

    # V70 gate
    groups_mut_70 = pstar2['cluster_70'].values
    groups_mut_30 = pstar2['cluster_30'].values

    def eval_correction(delta, groups, label):
        gkf = GroupKFold(n_splits=5)
        sse_corrected = 0
        sse_base_fold = 0
        for _, va in gkf.split(delta, y_true, groups):
            res_corrected = y_true[va] - (y_s76[va] + delta[va])
            res_base = y_true[va] - y_s76[va]
            sse_corrected += np.sum(res_corrected**2)
            sse_base_fold += np.sum(res_base**2)
        return float(sse_corrected), float(sse_base_fold)

    sse_a_70, sse_b_70 = eval_correction(pstar2['delta_a_70'].values, groups_mut_70, 'V70')
    sse_a_30, sse_b_30 = eval_correction(pstar2['delta_a_30'].values, groups_mut_30, 'V30')
    dsse_70 = sse_a_70 - sse_b_70
    dsse_30 = sse_a_30 - sse_b_30
    print(f"\n  Channel A: V70 ΔSSE = {dsse_70:+.2f}, V30 ΔSSE = {dsse_30:+.2f}")

    # -------------------------------------------------------------------------
    # 5. 2,000 cluster-bootstrap CI on V70
    # -------------------------------------------------------------------------
    unique_c70 = np.unique(groups_mut_70)
    c70_to_idx = {c: np.where(groups_mut_70==c)[0] for c in unique_c70}
    res_base = y_true - y_s76
    res_corr = y_true - (y_s76 + pstar2['delta_a_70'].values)

    boot_dsse = []
    np.random.seed(42)
    for _ in range(2000):
        c_samp = np.random.choice(unique_c70, size=len(unique_c70), replace=True)
        idx = np.concatenate([c70_to_idx[c] for c in c_samp])
        boot_dsse.append(float(np.sum(res_corr[idx]**2) - np.sum(res_base[idx]**2)))
    ci_lo = float(np.percentile(boot_dsse, 2.5))
    ci_hi = float(np.percentile(boot_dsse, 97.5))
    print(f"  Bootstrap 95% CI (V70 ΔSSE): [{ci_lo:+.2f}, {ci_hi:+.2f}]")

    status = "QUALIFIED" if (ci_hi < 0 and dsse_30 <= 0) else \
             ("DEFER_V30" if dsse_30 > 0 else "DEFER_CI")
    print(f"  Status: {status}")

    # Save mutation-level OOF
    pstar2[['mutation_key','complex_id','delta_a_70','delta_a_30',
            'oof_bias_70','oof_bias_30']].to_csv(
        "results/stage89/STAGE89_CHANNEL_A_OOF.csv", index=False)

    result = dict(
        stage=89, channel='A_complex_bias',
        bias_pred_pearson_v70=float(pr_70),
        bias_pred_pearson_v30=float(pr_30),
        cap=CAP,
        dsse_v70=dsse_70, dsse_v30=dsse_30,
        ci_95=[ci_lo, ci_hi],
        status=status
    )
    with open("results/stage89/STAGE89_CHANNEL_A.json", "w") as f:
        json.dump(result, f, indent=2)
    print("  Saved: results/stage89/STAGE89_CHANNEL_A.json")
    print("="*80)

if __name__ == '__main__':
    main()
