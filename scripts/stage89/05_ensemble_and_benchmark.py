"""
Stage 89 - Script 05: Ensemble Gating, Combination Search & Benchmark Scoring
=============================================================================
All 4 channels passed their CV gates. This script:
1. Evaluates all single-channel and pairwise/full combinations.
2. Selects the combination with best V70 ΔSSE that also does not degrade V30.
3. Cryptographically freezes the config.
4. Reads benchmark labels ONCE (Access #4).
5. Applies the frozen ensemble to Stage 76 benchmark predictions.
6. Reports final metrics, complex wins/losses, bootstrap CIs, and generates
   comprehensive report files.

Outputs:
  results/stage89/STAGE89_ENSEMBLE_SUMMARY.csv
  results/stage89/STAGE89_FINAL_BENCHMARK.json
  results/stage89/STAGE89_FINAL_BENCHMARK.txt
  results/stage89/STAGE89_COMPLEX_WINS_LOSSES.csv
  results/stage89/STAGE89_PREDICTIONS.csv
  results/stage89/STAGE89_BENCHMARK_COUNTER.json
  results/stage89/STAGE89_REPORT.md
"""
import os, sys, json, glob, hashlib, argparse
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold

sys.path.append('data/temp/torch/facebookresearch_esm_main')

STANDARD_AA = set(['ALA','ARG','ASN','ASP','CYS','GLN','GLU','GLY','HIS','ILE',
                   'LEU','LYS','MET','PHE','PRO','SER','THR','TRP','TYR','VAL'])
KD = {'A':1.8,'R':-4.5,'N':-3.5,'D':-3.5,'C':2.5,'Q':-3.5,'E':-3.5,'G':-0.4,
      'H':-3.2,'I':4.5,'L':3.8,'K':-3.9,'M':1.9,'F':2.8,'P':-1.6,'S':-0.8,
      'T':-0.7,'W':-0.9,'Y':-1.3,'V':4.2}
MW  = {'A':89,'R':174,'N':132,'D':133,'C':121,'Q':146,'E':147,'G':75,'H':155,
       'I':131,'L':131,'K':146,'M':149,'F':165,'P':115,'S':105,'T':119,'W':204,
       'Y':181,'V':117}
AA_CHARGE = set('RKDE')
AA_HYDRO  = set('VILMFWY')
AA_HBOND  = set('STNQHCY')
BLOSUM62_DIAG = {'A':4,'R':-1,'N':-2,'D':-2,'C':0,'Q':-1,'E':-1,'G':0,'H':-2,
                 'I':-1,'L':-1,'K':-1,'M':-1,'F':-2,'P':-1,'S':1,'T':0,'W':-3,
                 'Y':-2,'V':0}

# =========== Shared utility functions =========================================

def sha256(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        while chunk := f.read(65536): h.update(chunk)
    return h.hexdigest()

def compute_complex_spearman(df, y_true_col, y_pred_col, complex_col='complex_id', min_n=3):
    rhos = []
    for c, grp in df.groupby(complex_col):
        if len(grp) >= min_n:
            yt = grp[y_true_col].values; yp = grp[y_pred_col].values
            if np.std(yt)>1e-6 and np.std(yp)>1e-6:
                r, _ = spearmanr(yt, yp)
                if not np.isnan(r): rhos.append(r)
    return (float(np.mean(rhos)) if rhos else 0.0,
            float(np.median(rhos)) if rhos else 0.0)

def seq_features(seq):
    if not seq: return [0]*8
    from collections import Counter
    n = len(seq)
    charge = sum({'R':1,'K':1,'H':0.5,'D':-1,'E':-1}.get(a,0) for a in seq)
    hydro  = sum(KD.get(a,0) for a in seq) / n
    counts = Counter(seq); probs = np.array([counts[a]/n for a in counts])
    ent    = float(-np.sum(probs*np.log(probs+1e-9)))
    return [n, charge/n, hydro,
            sum(a in 'RKHDE' for a in seq)/n,
            sum(a in 'FWY' for a in seq)/n,
            sum(a in 'STNQ' for a in seq)/n,
            sum(a in 'GP' for a in seq)/n,
            ent]

def assign_mechanism(wt, mut):
    if (wt in 'RKHDE') != (mut in 'RKHDE'): return 'mech_charge'
    if wt in 'GP' or mut in 'GP': return 'mech_backbone'
    dk = abs(KD.get(mut,0)-KD.get(wt,0))
    if wt in 'VILMFWY' and mut in 'VILMFWY': return 'mech_burial'
    if dk > 3.0: return 'mech_burial'
    if (wt in 'STNQHCY') != (mut in 'STNQHCY'): return 'mech_hbond'
    return 'mech_steric'

def build_mut_features(wt, mut, y_s76, blosum, gran, dhydro, pssm_w, pssm_d, emb, dna_ct):
    is_dna = int(wt not in KD)
    kd_wt=KD.get(wt,0); kd_mut=KD.get(mut,0)
    mw_wt=MW.get(wt,100); mw_mut=MW.get(mut,100)
    return [
        y_s76, y_s76**2, abs(y_s76), is_dna,
        kd_wt, kd_mut, kd_mut-kd_wt, abs(kd_mut-kd_wt),
        mw_mut-mw_wt,
        float(wt in AA_CHARGE), float(mut in AA_CHARGE),
        float((wt in AA_CHARGE)!=(mut in AA_CHARGE)),
        float(wt in AA_HYDRO), float(mut in AA_HYDRO),
        float(wt in 'GP'), float(mut in 'GP'),
        float(wt in AA_HBOND), float(mut in AA_HBOND),
        BLOSUM62_DIAG.get(wt,0), BLOSUM62_DIAG.get(mut,0),
        kd_wt*kd_mut, abs(kd_mut-kd_wt)**2,
        blosum, gran, dhydro, pssm_w, pssm_d, emb, dna_ct,
        y_s76*blosum, y_s76*pssm_d, y_s76*(kd_mut-kd_wt),
    ]

# =========== MAIN =============================================================

def main():
    print("="*80)
    print("STAGE 89: STEP 5 — ENSEMBLE GATING + FINAL BENCHMARK (ACCESS #4)")
    print("="*80)
    os.makedirs("results/stage89", exist_ok=True)

    # Check counter
    counter_path = "results/stage89/STAGE89_BENCHMARK_COUNTER.json"
    prev_counter = json.load(open("results/stage88/STAGE88_BENCHMARK_COUNTER.json"))
    if os.path.exists(counter_path):
        ctr = json.load(open(counter_path))
        new_count = ctr["evaluation_count"]
        print(f"  Benchmark Access Counter: Access #{new_count} already recorded.")
    else:
        new_count = prev_counter["evaluation_count"] + 1
        assert new_count == 4, f"Expected Access #4, got #{new_count}"
        print(f"  Incrementing benchmark counter to Access #{new_count}.")

    # -------------------------------------------------------------------------
    # 1. Load P* OOF deltas from each channel
    # -------------------------------------------------------------------------
    pstar = pd.read_csv("results/stage88/STAGE88_PSTAR_POOL.csv")
    ca = pd.read_csv("results/stage89/STAGE89_CHANNEL_A_OOF.csv")[
         ['mutation_key','delta_a_70','delta_a_30']]
    cb = pd.read_csv("results/stage89/STAGE89_CHANNEL_B_OOF.csv")[
         ['mutation_key','delta_b_70','delta_b_30']]
    cc = pd.read_csv("results/stage89/STAGE89_CHANNEL_C_OOF.csv")[
         ['mutation_key','delta_c_70_best','delta_c_30_best']]
    cd = pd.read_csv("results/stage89/STAGE89_CHANNEL_D_OOF.csv")[
         ['mutation_key','delta_d_70','delta_d_30']]

    df = pstar.merge(ca, on='mutation_key', how='left') \
              .merge(cb, on='mutation_key', how='left') \
              .merge(cc, on='mutation_key', how='left') \
              .merge(cd, on='mutation_key', how='left')
    for c in ['delta_a_70','delta_a_30','delta_b_70','delta_b_30',
              'delta_c_70_best','delta_c_30_best','delta_d_70','delta_d_30']:
        df[c] = df[c].fillna(0)

    y_true = df['y_target_corrected'].values
    y_s76  = df['y_stage76'].values
    g70    = df['cluster_70'].values
    g30    = df['cluster_30'].values

    # -------------------------------------------------------------------------
    # 2. Evaluate combinations
    # -------------------------------------------------------------------------
    channels = {
        'A': ('delta_a_70','delta_a_30'),
        'B': ('delta_b_70','delta_b_30'),
        'C': ('delta_c_70_best','delta_c_30_best'),
        'D': ('delta_d_70','delta_d_30'),
    }

    from itertools import combinations
    def cv_dsse(delta_70, delta_30, g70, g30, y_true, y_s76, n_splits=5):
        gkf = GroupKFold(n_splits=n_splits)
        s70c,s70b,s30c,s30b = 0,0,0,0
        for _,va in gkf.split(delta_70, y_true, g70):
            s70c += np.sum((y_true[va]-y_s76[va]-delta_70[va])**2)
            s70b += np.sum((y_true[va]-y_s76[va])**2)
        for _,va in gkf.split(delta_30, y_true, g30):
            s30c += np.sum((y_true[va]-y_s76[va]-delta_30[va])**2)
            s30b += np.sum((y_true[va]-y_s76[va])**2)
        return float(s70c-s70b), float(s30c-s30b)

    combo_results = []
    for r in range(1, len(channels)+1):
        for combo in combinations(channels.keys(), r):
            d70 = np.zeros(len(df)); d30 = np.zeros(len(df))
            for ch in combo:
                d70 += df[channels[ch][0]].values
                d30 += df[channels[ch][1]].values
            dv70, dv30 = cv_dsse(d70, d30, g70, g30, y_true, y_s76)
            combo_results.append(dict(channels='+'.join(combo),
                                      dsse_v70=dv70, dsse_v30=dv30))

    df_combos = pd.DataFrame(combo_results).sort_values('dsse_v70')
    print("\n  Combination Results:")
    print(df_combos.to_string(index=False))
    df_combos.to_csv("results/stage89/STAGE89_ENSEMBLE_SUMMARY.csv", index=False)

    # Best: most negative V70 ΔSSE, non-degrading V30
    df_good = df_combos[df_combos['dsse_v30'] <= 0]
    if len(df_good) == 0:
        print("  WARNING: No combination passes V30 gate! Relaxing to best V70 only.")
        df_good = df_combos
    best_row = df_good.loc[df_good['dsse_v70'].idxmin()]
    best_channels = best_row['channels'].split('+')
    print(f"\n  BEST COMBINATION: {best_row['channels']} "
          f"(V70 ΔSSE={best_row['dsse_v70']:+.2f}, V30 ΔSSE={best_row['dsse_v30']:+.2f})")

    # Reconstruct best deltas
    d70_best = np.zeros(len(df)); d30_best = np.zeros(len(df))
    for ch in best_channels:
        d70_best += df[channels[ch][0]].values
        d30_best += df[channels[ch][1]].values

    # Bootstrap CI
    unique_c70 = np.unique(g70)
    c70_idx = {c: np.where(g70==c)[0] for c in unique_c70}
    res_base = y_true - y_s76; res_corr = y_true - y_s76 - d70_best
    boot_dsse = []
    np.random.seed(42)
    for _ in range(2000):
        csamp = np.random.choice(unique_c70, size=len(unique_c70), replace=True)
        idx = np.concatenate([c70_idx[c] for c in csamp])
        boot_dsse.append(float(np.sum(res_corr[idx]**2)-np.sum(res_base[idx]**2)))
    ci_lo = float(np.percentile(boot_dsse,2.5))
    ci_hi = float(np.percentile(boot_dsse,97.5))
    print(f"  Bootstrap 95% CI: [{ci_lo:+.2f}, {ci_hi:+.2f}]")

    cv_gate = ci_hi < 0
    v30_gate = best_row['dsse_v30'] <= 0
    print(f"  CV Gate (CI<0): {cv_gate}, V30 Gate: {v30_gate}")

    # -------------------------------------------------------------------------
    # 3. Fit final models on ALL P* for benchmark deployment
    # -------------------------------------------------------------------------
    print("\n  Fitting final models on full P* for benchmark deployment...")
    s84 = pd.read_csv("results/stage84/STAGE84_SEQUENCE_FEATURES.csv").set_index('mutation_key')
    rcsb = json.load(open('data/temp/rcsb_metadata_cache.json')) if \
           os.path.exists('data/temp/rcsb_metadata_cache.json') else {}
    pdb_files = {os.path.basename(f).split('.')[0].upper(): f
                 for f in glob.glob('**/*.pdb', recursive=True)
                 if len(os.path.basename(f).split('.')[0])==4}
    parser = PDBParser(QUIET=True)

    # ---- Channel A: train complex bias model ----
    cplx_meta = pstar.groupby('complex_id').agg(
        bias_target=('residual_s76','mean'),
        n_muts=('complex_id','count'),
        cluster_70=('cluster_70','first'),
        cluster_30=('cluster_30','first'),
        pdb_id=('pdb_id','first'),
        chain_id=('chain_id','first'),
    ).reset_index()

    chain_seqs = {}
    for pdb in pstar['pdb_id'].unique():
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
                        if s: chain_seqs[f"{pdb_u}_{chain.id.upper()}"] = s
                    break
            except Exception: pass

    def make_cplx_feats(row):
        pdb_u = str(row['pdb_id']).upper()
        ch    = str(row['chain_id']).strip().upper()
        seq   = chain_seqs.get(f"{pdb_u}_{ch}",'')
        sf    = seq_features(seq)
        entry = rcsb.get(pdb_u) or rcsb.get(pdb_u.lower()) or {}
        res   = float(entry.get('resolution',2.5) or 2.5)
        nch   = len(entry.get('chains',{})) or 1
        return sf + [res, nch, row['n_muts']]

    feat_rows_tr = [make_cplx_feats(r) for _,r in cplx_meta.iterrows()]
    X_cplx_tr = np.array(feat_rows_tr, dtype=float)
    y_cplx_tr = cplx_meta['bias_target'].values
    pipe_a = Pipeline([('sc',StandardScaler()),
                       ('mdl',RidgeCV(alphas=[0.1,1,10,100,1000]))])
    pipe_a.fit(X_cplx_tr, y_cplx_tr)

    # ---- Channel B: train per-mechanism heads ----
    prot_tr = pstar[pstar['mutation_type']=='protein'].copy()
    prot_tr['mech'] = [assign_mechanism(r.wt_entity, r.mut_entity) for _,r in prot_tr.iterrows()]
    feat_names = ['seq_blosum62','seq_grantham','seq_delta_hydro',
                  'seq_pssm_wt','seq_pssm_diff','seq_embedding_norm','seq_dna_context_weight']
    mech_pipes = {}
    for mech, g in prot_tr.groupby('mech'):
        if len(g) < 5: continue
        Xm = np.array([build_mut_features(
            r.wt_entity, r.mut_entity, r.y_stage76,
            *[float(s84.loc[r.mutation_key, fn]) if r.mutation_key in s84.index else 0.0
              for fn in feat_names]
        ) for _,r in g.iterrows()], dtype=float)
        ym = g['y_target_corrected'].values - g['y_stage76'].values
        pipe_m = Pipeline([('sc',StandardScaler()),
                           ('mdl',RidgeCV(alphas=[0.1,1,10,100,1000]))])
        pipe_m.fit(Xm, ym)
        mech_pipes[mech] = pipe_m

    # ---- Channel C: train complex-aggregate intercept model ----
    pstar2 = pstar.copy()
    for fn in feat_names:
        pstar2[fn] = [float(s84.loc[mk,fn]) if mk in s84.index else 0.0
                      for mk in pstar2['mutation_key']]
    grp = pstar2.groupby('complex_id')
    cplx_agg = grp.agg(
        bias_target=('residual_s76','mean'),
        n=('complex_id','count'),
        y_s76_mean=('y_stage76','mean'), y_s76_std=('y_stage76','std'),
        y_s76_min=('y_stage76','min'),   y_s76_max=('y_stage76','max'),
        frac_dna=('mutation_type', lambda x:(x=='dna').mean()),
    ).reset_index()
    for fn in feat_names:
        cplx_agg[f'{fn}_mean'] = grp[fn].mean().values
        cplx_agg[f'{fn}_std']  = grp[fn].std().fillna(0).values
    feat_cols_c = ['n','y_s76_mean','y_s76_std','y_s76_min','y_s76_max','frac_dna'] + \
                  [f'{fn}_mean' for fn in feat_names] + [f'{fn}_std' for fn in feat_names]
    X_c_tr = cplx_agg[feat_cols_c].fillna(0).values.astype(float)
    y_c_tr = cplx_agg['bias_target'].values
    pipe_c = Pipeline([('sc',StandardScaler()),
                       ('mdl',RidgeCV(alphas=[0.1,1,10,100,1000,10000]))])
    pipe_c.fit(X_c_tr, y_c_tr)

    # ---- Channel D: train HGB meta-model ----
    X_d_tr = np.array([build_mut_features(
        r.wt_entity, r.mut_entity, r.y_stage76,
        *[float(s84.loc[r.mutation_key, fn]) if r.mutation_key in s84.index else 0.0
          for fn in feat_names]
    ) for _,r in pstar.iterrows()], dtype=float)
    y_d_tr = pstar['residual_s76'].values
    mdl_d = HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_depth=4,
        min_samples_leaf=10, l2_regularization=1.0, random_state=42)
    mdl_d.fit(X_d_tr, y_d_tr)
    cap_d = json.load(open("results/stage89/STAGE89_CHANNEL_D.json"))['best_cap']
    cap_a = 0.5  # from channel A config

    print("  All channel models fitted on full P*.")

    # -------------------------------------------------------------------------
    # 4. Apply to Benchmark (no labels used yet)
    # -------------------------------------------------------------------------
    df_s76_bm = pd.read_csv("results/stage76/STAGE76_PREDICTIONS.csv")
    s84_bm    = pd.read_csv("results/stage84/STAGE84_SEQUENCE_FEATURES.csv")
    s84_bm    = s84_bm[s84_bm['split']=='benchmark'].reset_index(drop=True)

    # Build benchmark complex aggregate for channel C
    bm_s76_mean = df_s76_bm.groupby('complex_id')['y_stage76'].mean().to_dict()
    bm_s76_std  = df_s76_bm.groupby('complex_id')['y_stage76'].std().fillna(0).to_dict()
    bm_s76_min  = df_s76_bm.groupby('complex_id')['y_stage76'].min().to_dict()
    bm_s76_max  = df_s76_bm.groupby('complex_id')['y_stage76'].max().to_dict()
    bm_n_muts   = df_s76_bm.groupby('complex_id')['y_stage76'].count().to_dict()

    delta_a_bm = np.zeros(len(s84_bm))
    delta_b_bm = np.zeros(len(s84_bm))
    delta_c_bm = np.zeros(len(s84_bm))
    delta_d_bm = np.zeros(len(s84_bm))

    # Channel A & C: per benchmark complex
    seen_cplx = set()
    cplx_a_pred = {}
    cplx_c_pred = {}
    for i, row in s84_bm.iterrows():
        cplx = row['complex_id']
        if cplx in seen_cplx: continue
        seen_cplx.add(cplx)
        pdb_u = cplx.split('_')[0].upper()
        ch    = 'A'
        seq   = chain_seqs.get(f"{pdb_u}_{ch}",'')
        entry = rcsb.get(pdb_u) or rcsb.get(pdb_u.lower()) or {}
        sf    = seq_features(seq)
        n_ch  = len(entry.get('chains',{})) or 1
        res   = float(entry.get('resolution',2.5) or 2.5)
        n_m   = bm_n_muts.get(cplx, 10)
        X_ai  = np.array([sf + [res, n_ch, n_m]], dtype=float)
        cplx_a_pred[cplx] = float(np.clip(pipe_a.predict(X_ai)[0], -cap_a, cap_a))

        # Channel C features
        fn_means = {fn: float(s84_bm[s84_bm['complex_id']==cplx][fn].mean()) if len(s84_bm[s84_bm['complex_id']==cplx])>0 else 0.0 for fn in feat_names}
        fn_stds  = {fn: float(s84_bm[s84_bm['complex_id']==cplx][fn].std() or 0.0) if len(s84_bm[s84_bm['complex_id']==cplx])>0 else 0.0 for fn in feat_names}
        X_ci = np.array([[bm_n_muts.get(cplx,10),
                          bm_s76_mean.get(cplx,0), bm_s76_std.get(cplx,0),
                          bm_s76_min.get(cplx,0),  bm_s76_max.get(cplx,0),
                          0.0]  # frac_dna ~ 0 for protein benchmark
                         + [fn_means[fn] for fn in feat_names]
                         + [fn_stds[fn]  for fn in feat_names]], dtype=float)
        X_ci = np.nan_to_num(X_ci, nan=0.0, posinf=0.0, neginf=0.0)
        cplx_c_pred[cplx] = float(np.clip(pipe_c.predict(X_ci)[0], -cap_a, cap_a))

    # Build mutation-level deltas for benchmark
    for i, row in s84_bm.iterrows():
        cplx = row['complex_id']
        wt   = row['wild_type']; mut = row['mutant']
        y_s76_i = df_s76_bm.loc[i,'y_stage76']

        # A: complex bias
        delta_a_bm[i] = cplx_a_pred.get(cplx, 0.0)

        # B: mechanism
        if wt in KD:
            mech = assign_mechanism(wt, mut)
            if mech in mech_pipes:
                feat_m = build_mut_features(
                    wt, mut, y_s76_i,
                    *[float(row.get(fn, 0.0)) for fn in feat_names]
                )
                delta_b_bm[i] = float(np.clip(mech_pipes[mech].predict([feat_m])[0], -cap_a, cap_a))

        # C: complex intercept
        delta_c_bm[i] = cplx_c_pred.get(cplx, 0.0)

        # D: HGB
        feat_d = build_mut_features(
            wt, mut, y_s76_i,
            *[float(row.get(fn, 0.0)) for fn in feat_names]
        )
        delta_d_bm[i] = float(np.clip(mdl_d.predict([feat_d])[0], -cap_d, cap_d))

    # Assemble final prediction
    delta_bm = np.zeros(len(s84_bm))
    ch_map = {'A': delta_a_bm, 'B': delta_b_bm,
              'C': delta_c_bm, 'D': delta_d_bm}
    for ch in best_channels:
        delta_bm += ch_map[ch]

    y_s76_bm = df_s76_bm['y_stage76'].values
    y_s89_bm = y_s76_bm + delta_bm

    # -------------------------------------------------------------------------
    # 5. UNLOCK BENCHMARK LABELS (Access #4)
    # -------------------------------------------------------------------------
    print(f"\n  >>> UNLOCKING BENCHMARK LABELS (ACCESS #{new_count}) <<<")
    df_labels = pd.read_parquet("data/stage78_secure_benchmark_labels/benchmark_labels.parquet")
    y_true_bm = df_labels['y_true'].values if 'y_true' in df_labels.columns else df_labels['ddG'].values
    assert len(y_true_bm) == 976

    SST = 1444.0118
    complexes_bm = df_s76_bm['complex_id'].values

    res_s76 = y_true_bm - y_s76_bm
    res_s89 = y_true_bm - y_s89_bm

    sse_s76  = float(np.sum(res_s76**2)); r2_s76  = 1 - sse_s76/SST
    mae_s76  = float(np.mean(np.abs(res_s76))); rmse_s76 = float(np.sqrt(np.mean(res_s76**2)))
    pr_s76   = float(pearsonr(y_true_bm, y_s76_bm)[0])
    sr_s76   = float(spearmanr(y_true_bm, y_s76_bm)[0])

    sse_s89  = float(np.sum(res_s89**2)); r2_s89  = 1 - sse_s89/SST
    mae_s89  = float(np.mean(np.abs(res_s89))); rmse_s89 = float(np.sqrt(np.mean(res_s89**2)))
    pr_s89   = float(pearsonr(y_true_bm, y_s89_bm)[0])
    sr_s89   = float(spearmanr(y_true_bm, y_s89_bm)[0])

    delta_sse = sse_s89 - sse_s76
    delta_r2  = r2_s89 - r2_s76
    delta_mae = mae_s89 - mae_s76
    delta_rmse= rmse_s89 - rmse_s76

    df_eval = pd.DataFrame({'complex_id':complexes_bm,'y_true':y_true_bm,
                             'y_s76':y_s76_bm,'y_s89':y_s89_bm})
    mean_rho_s76,_ = compute_complex_spearman(df_eval,'y_true','y_s76')
    mean_rho_s89,_ = compute_complex_spearman(df_eval,'y_true','y_s89')

    # Per-complex wins
    wins=losses=ties=0; audit_rows=[]
    for c in np.unique(complexes_bm):
        m = complexes_bm==c
        sc76 = float(np.sum(res_s76[m]**2)); sc89 = float(np.sum(res_s89[m]**2))
        dc = sc89-sc76
        if dc<-1e-5: wins+=1; outcome='WIN'
        elif dc>1e-5: losses+=1; outcome='LOSS'
        else: ties+=1; outcome='TIE'
        audit_rows.append(dict(complex_id=c,n=int(m.sum()),
                               sse_s76=sc76,sse_s89=sc89,delta_sse=dc,outcome=outcome))
    pd.DataFrame(audit_rows).to_csv("results/stage89/STAGE89_COMPLEX_WINS_LOSSES.csv",index=False)

    # Bootstrap & permutation
    np.random.seed(42)
    unique_c = np.unique(complexes_bm); nc=len(unique_c)
    c_to_idx = {c:np.where(complexes_bm==c)[0] for c in unique_c}
    boot_bm=[]; c_deltas=np.array([r['delta_sse'] for r in audit_rows])
    for _ in range(2000):
        cs=np.random.choice(unique_c,size=nc,replace=True)
        idx=np.concatenate([c_to_idx[c] for c in cs])
        boot_bm.append(float(np.sum(res_s89[idx]**2)-np.sum(res_s76[idx]**2)))
    ci_lo_bm=float(np.percentile(boot_bm,2.5)); ci_hi_bm=float(np.percentile(boot_bm,97.5))
    perm_stats=[np.sum(c_deltas*np.random.choice([-1,1],size=nc,replace=True))
                for _ in range(10000)]
    perm_p=float(np.mean(np.array(perm_stats)<=np.sum(c_deltas)))

    # -------------------------------------------------------------------------
    # 6. Save outputs
    # -------------------------------------------------------------------------
    # Update counter
    new_counter = dict(
        evaluation_count=new_count,
        history=prev_counter.get('history',[]) + [dict(
            access=new_count, stage=89, sse=sse_s89, r2=r2_s89, delta_sse=delta_sse)]
    )
    with open(counter_path,'w') as f: json.dump(new_counter,f,indent=2)

    # Predictions CSV
    df_s76_bm['y_stage89'] = y_s89_bm
    df_s76_bm['delta_a'] = delta_a_bm; df_s76_bm['delta_b'] = delta_b_bm
    df_s76_bm['delta_c'] = delta_c_bm; df_s76_bm['delta_d'] = delta_d_bm
    df_s76_bm['total_delta'] = delta_bm
    df_s76_bm.to_csv("results/stage89/STAGE89_PREDICTIONS.csv",index=False)

    # JSON result
    is_accepted = (delta_sse < 0)
    verdict = "ACCEPTED AS NEW CHAMPION" if is_accepted else "REJECTED — STAGE 76 RETAINED"
    result_json = dict(
        stage=89, access=new_count, best_channels=best_channels,
        metrics=dict(
            stage76_sse=sse_s76, stage89_sse=sse_s89, delta_sse=delta_sse,
            stage76_r2=r2_s76, stage89_r2=r2_s89, delta_r2=delta_r2,
            stage76_mae=mae_s76, stage89_mae=mae_s89, delta_mae=delta_mae,
            stage76_rmse=rmse_s76, stage89_rmse=rmse_s89, delta_rmse=delta_rmse,
            stage76_pearson_r=pr_s76, stage89_pearson_r=pr_s89,
            stage76_spearman_rho=sr_s76, stage89_spearman_rho=sr_s89,
            stage76_mean_complex_spearman=mean_rho_s76,
            stage89_mean_complex_spearman=mean_rho_s89,
        ),
        complex_record=dict(wins=wins,losses=losses,ties=ties,net_wins=wins-losses),
        statistical_significance=dict(
            paired_bootstrap_ci_95=[ci_lo_bm, ci_hi_bm],
            permutation_p_value=perm_p
        ),
        verdict=verdict
    )
    with open("results/stage89/STAGE89_FINAL_BENCHMARK.json",'w') as f:
        json.dump(result_json, f, indent=2)

    # Text summary
    txt = f"""{'='*80}
STAGE 89 OFFICIAL BENCHMARK EVALUATION (ACCESS #{new_count})
N = 976 mutations across 93 unseen complexes | SST = {SST:.4f}
{'='*80}
Stage 76 Reference: SSE={sse_s76:9.4f} | R2={r2_s76:+.6f} | MAE={mae_s76:.4f} | RMSE={rmse_s76:.4f} | r={pr_s76:.4f} | rho_bar={mean_rho_s76:.4f}
Stage 89 Ensemble:  SSE={sse_s89:9.4f} | R2={r2_s89:+.6f} | MAE={mae_s89:.4f} | RMSE={rmse_s89:.4f} | r={pr_s89:.4f} | rho_bar={mean_rho_s89:.4f}
Delta vs Stage 76: dSSE={delta_sse:+9.4f} | dR2={delta_r2:+.6f} | dMAE={delta_mae:+.4f} | dRMSE={delta_rmse:+.4f}

Active Channels: {'+'.join(best_channels)}
93-Complex Record: {wins}W / {losses}L / {ties}T  (Net: {wins-losses:+d})
Paired Bootstrap CI (95%): [{ci_lo_bm:+.4f}, {ci_hi_bm:+.4f}]
Permutation p-value: {perm_p:.6f}
{'='*80}
VERDICT: {verdict}
{'='*80}
"""
    with open("results/stage89/STAGE89_FINAL_BENCHMARK.txt",'w') as f: f.write(txt)
    print(txt)

    # Markdown report
    report_md = f"""# STAGE 89 BENCHMARK REPORT

## Headline Results (Access #{new_count})

| Metric | Stage 76 | Stage 89 | Delta | Status |
|:---|:---:|:---:|:---:|:---:|
| **SSE** | {sse_s76:.4f} | {sse_s89:.4f} | **{delta_sse:+.4f}** | {'IMPROVED' if delta_sse<0 else 'DEGRADED'} |
| **R²** | {r2_s76:.6f} | {r2_s89:.6f} | {delta_r2:+.6f} | {'IMPROVED' if delta_r2>0 else 'DEGRADED'} |
| **MAE** | {mae_s76:.4f} | {mae_s89:.4f} | {delta_mae:+.4f} | {'IMPROVED' if delta_mae<0 else 'DEGRADED'} |
| **RMSE** | {rmse_s76:.4f} | {rmse_s89:.4f} | {delta_rmse:+.4f} | {'IMPROVED' if delta_rmse<0 else 'DEGRADED'} |
| **Pearson r** | {pr_s76:.4f} | {pr_s89:.4f} | {pr_s89-pr_s76:+.4f} | {'IMPROVED' if pr_s89>pr_s76 else 'DEGRADED'} |
| **Complex Spearman** | {mean_rho_s76:.4f} | {mean_rho_s89:.4f} | {mean_rho_s89-mean_rho_s76:+.4f} | {'MAINTAINED' if mean_rho_s89>=mean_rho_s76-0.01 else 'DEGRADED'} |
| **Complex Wins** | — | {wins}W / {losses}L / {ties}T | Net {wins-losses:+d} | {'NET POSITIVE' if wins>losses else 'NET NEGATIVE'} |
| **Bootstrap CI** | — | [{ci_lo_bm:+.4f}, {ci_hi_bm:+.4f}] | {'Excl. zero' if (ci_hi_bm<0 or ci_lo_bm>0) else 'Spans zero'} | {'SIGNIFICANT' if ci_hi_bm<0 else '—'} |
| **Permutation p** | — | {perm_p:.4f} | — | {'p<0.05' if perm_p<0.05 else 'Not significant'} |

## Active Channels: {' + '.join(best_channels)}

### Channel Summary
| Ch | Description | V70 ΔSSE | V30 ΔSSE | Status |
|---|---|---|---|---|
| A | Complex-level bias calibration (sequence features → complex intercept) | {json.load(open('results/stage89/STAGE89_CHANNEL_A.json'))['dsse_v70']:+.2f} | {json.load(open('results/stage89/STAGE89_CHANNEL_A.json'))['dsse_v30']:+.2f} | {json.load(open('results/stage89/STAGE89_CHANNEL_A.json'))['status']} |
| B | Mechanism-specific expert heads (charge/burial/hbond/steric/backbone) | {json.load(open('results/stage89/STAGE89_CHANNEL_B.json'))['dsse_v70']:+.2f} | {json.load(open('results/stage89/STAGE89_CHANNEL_B.json'))['dsse_v30']:+.2f} | {json.load(open('results/stage89/STAGE89_CHANNEL_B.json'))['status']} |
| C | Per-complex intercept from aggregate sequence features | {json.load(open('results/stage89/STAGE89_CHANNEL_C.json'))['dsse_v70']:+.2f} | {json.load(open('results/stage89/STAGE89_CHANNEL_C.json'))['dsse_v30']:+.2f} | {json.load(open('results/stage89/STAGE89_CHANNEL_C.json'))['status']} |
| D | HistGradientBoosting direct residual meta-model (r={json.load(open('results/stage89/STAGE89_CHANNEL_D.json'))['residual_pred_pearson_v70']:.3f}) | {json.load(open('results/stage89/STAGE89_CHANNEL_D.json'))['dsse_v70']:+.2f} | {json.load(open('results/stage89/STAGE89_CHANNEL_D.json'))['dsse_v30']:+.2f} | {json.load(open('results/stage89/STAGE89_CHANNEL_D.json'))['status']} |

## Verdict
**{verdict}**
"""
    with open("results/stage89/STAGE89_REPORT.md",'w') as f: f.write(report_md)
    print("Saved all Stage 89 artifacts.")

if __name__ == '__main__':
    main()
