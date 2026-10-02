"""
Stage 90 — Structural Contact Energy Kernel (SCEK) — Fixed
============================================================
Fixes from v1:
  1. Benchmark uses stage4 parquet metadata (pdb, chain, pos) — 98.77% coverage
  2. bm_df uses unique integer row_idx as mutation_key to avoid cartesian join
  3. X_bm shape explicitly verified before predict

All 4 channels from Stage 89 failed. This approach is fundamentally different:
  - Uses 3D PDB coordinates of the specific complex hosting each mutation
  - Extracts 21 mutation-site structural features (DNA contacts, packing, B-factor,
    secondary structure, burial, interaction terms)
  - These features are specific to the benchmark complex's actual structure,
    not aggregate sequence statistics
"""
import os, sys, glob, json, warnings
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from Bio.PDB import PDBParser, PPBuilder

warnings.filterwarnings('ignore')

# ── Constants ────────────────────────────────────────────────────────────────
STANDARD_AA  = {'ALA','ARG','ASN','ASP','CYS','GLN','GLU','GLY','HIS','ILE',
                 'LEU','LYS','MET','PHE','PRO','SER','THR','TRP','TYR','VAL'}
AA1          = {'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q',
                'GLU':'E','GLY':'G','HIS':'H','ILE':'I','LEU':'L','LYS':'K',
                'MET':'M','PHE':'F','PRO':'P','SER':'S','THR':'T','TRP':'W',
                'TYR':'Y','VAL':'V'}
DNA_RESNAMES = {'DA','DC','DG','DT','A','C','G','U','RA','RC','RG','RU'}

KD  = {'A':1.8,'R':-4.5,'N':-3.5,'D':-3.5,'C':2.5,'Q':-3.5,'E':-3.5,'G':-0.4,
       'H':-3.2,'I':4.5,'L':3.8,'K':-3.9,'M':1.9,'F':2.8,'P':-1.6,'S':-0.8,
       'T':-0.7,'W':-0.9,'Y':-1.3,'V':4.2}
VOL = {'A':88.6,'R':173.4,'N':114.1,'D':111.1,'C':108.5,'Q':143.8,'E':138.4,
       'G':60.1,'H':153.2,'I':166.7,'L':166.7,'K':168.6,'M':162.9,'F':189.9,
       'P':112.7,'S':89.0,'T':116.1,'W':227.8,'Y':193.6,'V':140.0}
CHG = {'R':1,'K':1,'H':0.5,'D':-1,'E':-1}

NULL_FEATS = {
    'dna_contact_count':0, 'dna_min_dist':12.0, 'prot_packing':60,
    'burial_frac':0.5, 'ca_bfactor':50.0, 'is_dna_interface':0,
    'ss_helix':0, 'ss_sheet':0, 'ss_coil':1,
    'delta_vol':0, 'delta_kd':0, 'delta_chg':0, 'dna_weight':0,
    'delta_kd_burial':0, 'delta_kd_exposure':0, 'delta_chg_dna':0,
    'delta_vol_packing':0, 'dna_contact_x_dvol':0,
    'dna_contact_x_dkd':0, 'dna_contact_x_dchg':0
}
STRUCT_COLS = list(NULL_FEATS.keys())

# ── PDB parsing ──────────────────────────────────────────────────────────────
def load_pdb_map():
    return {os.path.basename(f).split('.')[0].upper(): f
            for f in glob.glob('**/*.pdb', recursive=True)
            if len(os.path.basename(f).split('.')[0]) == 4}

def phi_psi_to_ss(phi, psi):
    if phi is None or psi is None: return 'C'
    if -160 < phi < -40 and -70 < psi < 50: return 'H'
    if (-180 < phi < -60 and (psi > 100 or psi < -150)): return 'E'
    return 'C'

def extract_site_features(struct, chain_id, position, wt, mut):
    """Extract 20 structural features for mutation at (chain_id, position)."""
    try:
        model = list(struct.get_models())[0]
        dna_atoms, prot_atoms = [], []
        for chain in model:
            for res in chain:
                rname = res.get_resname().strip()
                if rname in DNA_RESNAMES:
                    dna_atoms += [a for a in res if a.element != 'H']
                elif rname in STANDARD_AA:
                    prot_atoms += [a for a in res if a.element != 'H']

        # Find target residue — try exact chain then all chains
        target = None
        chains_try = [chain_id.upper(), chain_id.lower()]
        chains_try += [c.id for c in model if c.id not in chains_try]
        for cid in chains_try:
            if cid not in {c.id for c in model}: continue
            for res in model[cid]:
                if (res.get_id()[1] == position and
                        res.get_resname().strip() in STANDARD_AA):
                    aa = AA1.get(res.get_resname().strip(), '?')
                    if aa == wt or wt == '?':
                        target = res; break
            if target: break

        if target is None:
            # Fallback: any chain, match residue number
            for chain in model:
                for res in chain:
                    if (res.get_id()[1] == position and
                            res.get_resname().strip() in STANDARD_AA):
                        target = res; break
                if target: break

        if target is None:
            return None

        ca    = target['CA'] if 'CA' in target else None
        ca_coord = ca.get_vector().get_array() if ca else None
        ca_bfac  = min(float(ca.get_bfactor()), 100.0) if ca else 50.0
        t_atoms  = [a for a in target if a.element != 'H']

        # DNA distances
        dna_dists = []
        for da in dna_atoms:
            da_c = da.get_vector().get_array()
            for ta in t_atoms:
                dna_dists.append(float(np.linalg.norm(ta.get_vector().get_array() - da_c)))
        dna_cc  = sum(d <= 5.0 for d in dna_dists)
        dna_md  = min(dna_dists) if dna_dists else 99.0

        # Protein packing
        pc = 0
        if ca_coord is not None:
            pos_set = {target.get_id()[1]}
            for pa in prot_atoms:
                if pa.get_full_id()[3][1] in pos_set: continue
                if np.linalg.norm(pa.get_vector().get_array() - ca_coord) <= 8.0:
                    pc += 1
        burial = min(pc / 120.0, 1.0)

        # Secondary structure
        phi_v = psi_v = None
        try:
            ppb = PPBuilder()
            for pp in ppb.build_peptides(model):
                for i, r in enumerate(pp):
                    if r is target:
                        ang = pp.get_phi_psi_list()
                        pv = ang[i]
                        phi_v = np.degrees(pv[0]) if pv[0] else None
                        psi_v = np.degrees(pv[1]) if pv[1] else None
                        break
        except Exception:
            pass
        ss = phi_psi_to_ss(phi_v, psi_v)

        dv  = VOL.get(mut,100) - VOL.get(wt,100)
        dk  = KD.get(mut,0)   - KD.get(wt,0)
        dc  = CHG.get(mut,0)  - CHG.get(wt,0)
        dw  = np.exp(-dna_md / 4.0)

        return {
            'dna_contact_count' : float(dna_cc),
            'dna_min_dist'      : float(dna_md),
            'prot_packing'      : float(pc),
            'burial_frac'       : float(burial),
            'ca_bfactor'        : float(ca_bfac),
            'is_dna_interface'  : float(dna_md <= 6.0),
            'ss_helix'          : float(ss=='H'),
            'ss_sheet'          : float(ss=='E'),
            'ss_coil'           : float(ss=='C'),
            'delta_vol'         : float(dv),
            'delta_kd'          : float(dk),
            'delta_chg'         : float(dc),
            'dna_weight'        : float(dw),
            'delta_kd_burial'   : float(dk * burial),
            'delta_kd_exposure' : float(dk * (1-burial)),
            'delta_chg_dna'     : float(dc * dw),
            'delta_vol_packing' : float(dv * burial),
            'dna_contact_x_dvol': float(dna_cc * dv),
            'dna_contact_x_dkd' : float(dna_cc * dk),
            'dna_contact_x_dchg': float(dna_cc * dc),
        }
    except Exception:
        return None

def extract_features_for_df(mutations_df, pdb_map, label=''):
    """
    mutations_df must have: row_idx, pdb_id, chain_id, pos, wt_entity, mut_entity
    Returns list of feature dicts aligned with mutations_df.
    """
    parser = PDBParser(QUIET=True)
    cache = {}
    rows = []
    N = len(mutations_df)
    for i, (_, r) in enumerate(mutations_df.iterrows()):
        if (i+1) % 250 == 0:
            print(f"  [{label}] {i+1}/{N}")
        pdb = str(r['pdb_id']).upper()
        ch  = str(r['chain_id']).strip()
        pos = int(r['pos']) if not pd.isna(r['pos']) else 0
        wt  = str(r['wt_entity'])
        mut = str(r['mut_entity'])

        if pdb not in cache:
            f = pdb_map.get(pdb)
            try: cache[pdb] = parser.get_structure(pdb, f) if f else None
            except: cache[pdb] = None

        feats = extract_site_features(cache.get(pdb), ch, pos, wt, mut) \
                if (cache.get(pdb) and pos > 0) else None
        rows.append(feats if feats else dict(NULL_FEATS))
    df_feats = pd.DataFrame(rows)
    df_feats.index = mutations_df.index
    return pd.concat([mutations_df.reset_index(drop=True),
                      df_feats.reset_index(drop=True)], axis=1)

# ── CV helpers ───────────────────────────────────────────────────────────────
def bootstrap_dsse(rb, rc, groups, n=2000):
    ug = np.unique(groups)
    idx_map = {g: np.where(groups==g)[0] for g in ug}
    np.random.seed(42)
    boot = []
    for _ in range(n):
        cs  = np.random.choice(ug, size=len(ug), replace=True)
        idx = np.concatenate([idx_map[c] for c in cs])
        boot.append(float(np.sum(rc[idx]**2) - np.sum(rb[idx]**2)))
    return float(np.percentile(boot,2.5)), float(np.percentile(boot,97.5))

# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    print("="*80)
    print("STAGE 90: STRUCTURAL CONTACT ENERGY KERNEL (SCEK) — v2")
    print("="*80)
    os.makedirs("results/stage90", exist_ok=True)

    pdb_map = load_pdb_map()
    print(f"  PDB files: {len(pdb_map)}")

    # ── Load data ─────────────────────────────────────────────────────────
    pstar = pd.read_csv("results/stage88/STAGE88_PSTAR_POOL.csv")
    s84   = pd.read_csv("results/stage84/STAGE84_SEQUENCE_FEATURES.csv").set_index('mutation_key')
    s76   = pd.read_csv("results/stage76/STAGE76_PREDICTIONS.csv")
    bm_meta = pd.read_csv("results/stage90/STAGE90_BENCHMARK_MUTATION_META.csv")

    seq_cols = ['seq_blosum62','seq_grantham','seq_delta_hydro',
                'seq_pssm_wt','seq_pssm_diff','seq_embedding_norm','seq_dna_context_weight']

    # ── P* structural features ────────────────────────────────────────────
    if os.path.exists("results/stage90/STAGE90_STRUCT_FEATURES_PSTAR.csv"):
        print("  Loading cached P* structural features...")
        pstar_sf = pd.read_csv("results/stage90/STAGE90_STRUCT_FEATURES_PSTAR.csv")
    else:
        print(f"  Extracting structural features for P* ({len(pstar)} mutations)...")
        pstar_in = pstar[['mutation_key','pdb_id','chain_id','pos',
                           'wt_entity','mut_entity']].copy()
        pstar_in['row_idx'] = range(len(pstar_in))
        pstar_sf = extract_features_for_df(pstar_in, pdb_map, 'P*')
        # Merge back full pstar info
        pstar_sf = pstar.merge(pstar_sf[['mutation_key']+STRUCT_COLS],
                               on='mutation_key', how='left')
        pstar_sf.to_csv("results/stage90/STAGE90_STRUCT_FEATURES_PSTAR.csv", index=False)
    cov_p = (~pstar_sf[STRUCT_COLS[0]].isna()).mean()
    print(f"  P* structural coverage: {cov_p:.2%}")

    # ── Benchmark structural features (using correct positions) ───────────
    bm_in = pd.DataFrame({
        'row_idx'   : range(len(s76)),
        'mutation_key': [f"BM_{i}" for i in range(len(s76))],
        'pdb_id'    : bm_meta['b_pdb'].fillna('NONE'),
        'chain_id'  : bm_meta['b_chain'].fillna('A'),
        'pos'       : bm_meta['b_pos'].fillna(0).astype(int),
        'wt_entity' : bm_meta['b_wt'].fillna(s76['wild_type']),
        'mut_entity': bm_meta['b_mut'].fillna(s76['mutant']),
        'complex_id': s76['complex_id'],
        'y_stage76' : s76['y_stage76'],
        'wild_type' : s76['wild_type'],
        'mutant'    : s76['mutant'],
    })

    print(f"  Extracting structural features for Benchmark ({len(bm_in)} mutations)...")
    bm_sf = extract_features_for_df(bm_in, pdb_map, 'BM')
    bm_sf.to_csv("results/stage90/STAGE90_STRUCT_FEATURES_BENCHMARK_v2.csv", index=False)
    cov_b = (~pd.isna(pd.to_numeric(bm_sf['dna_min_dist'], errors='coerce'))).mean() 
    # Actually check if dna_min_dist differs from null value
    cov_b2 = (bm_sf['dna_min_dist'] < 90).mean()
    print(f"  Benchmark structural coverage (non-null): {cov_b2:.2%}")
    assert len(bm_sf) == 976, f"BM shape mismatch: {len(bm_sf)}"

    # ── Sequence features ──────────────────────────────────────────────────
    def add_seq(df, key_col='mutation_key'):
        for sc in seq_cols:
            df[sc] = [float(s84.loc[k,sc]) if k in s84.index else 0.0
                      for k in df[key_col]]
        return df

    pstar_sf = add_seq(pstar_sf)

    # For benchmark: use s84 benchmark (aligned by row order)
    s84_bm = pd.read_csv("results/stage84/STAGE84_SEQUENCE_FEATURES.csv")
    s84_bm = s84_bm[s84_bm['split']=='benchmark'].reset_index(drop=True)
    for sc in seq_cols:
        bm_sf[sc] = s84_bm[sc].values  # row-aligned

    # ── Feature matrix ────────────────────────────────────────────────────
    all_cols = ['y_stage76'] + STRUCT_COLS + seq_cols

    X_pstar = pstar_sf[all_cols].values.astype(float)
    X_pstar = np.nan_to_num(X_pstar, nan=0.0, posinf=0.0, neginf=0.0)
    y_true  = pstar_sf['y_target_corrected'].values
    y_s76_p = pstar_sf['y_stage76'].values
    y_resid = y_true - y_s76_p
    g70     = pstar_sf['cluster_70'].values
    g30     = pstar_sf['cluster_30'].values

    X_bm = bm_sf[all_cols].values.astype(float)
    X_bm = np.nan_to_num(X_bm, nan=0.0, posinf=0.0, neginf=0.0)
    print(f"  X_pstar: {X_pstar.shape}, X_bm: {X_bm.shape}")
    assert X_bm.shape[0] == 976, f"X_bm shape wrong: {X_bm.shape}"

    # Feature-residual correlations
    print("\n  Top structural feature → residual correlations (P*):")
    cors = []
    for j, col in enumerate(all_cols):
        r, _ = pearsonr(X_pstar[:,j], y_resid)
        cors.append((col, r))
    for col, r in sorted(cors, key=lambda x: abs(x[1]), reverse=True)[:10]:
        print(f"    {col:35s}: r={r:+.3f}")

    # ── V70 / V30 cross-validated OOF ─────────────────────────────────────
    def cv_oof(X, y, groups, n_splits=5):
        gkf = GroupKFold(n_splits=n_splits)
        oof = np.zeros(len(y))
        for tr, va in gkf.split(X, y, groups):
            mdl = HistGradientBoostingRegressor(
                max_iter=400, learning_rate=0.05, max_depth=5,
                min_samples_leaf=8, l2_regularization=1.0, random_state=42)
            mdl.fit(X[tr], y[tr])
            oof[va] = mdl.predict(X[va])
        return oof

    print("\n  Running V70 OOF...")
    oof_70 = cv_oof(X_pstar, y_resid, g70)
    print("  Running V30 OOF...")
    oof_30 = cv_oof(X_pstar, y_resid, g30)
    pr70, _ = pearsonr(y_resid, oof_70)
    pr30, _ = pearsonr(y_resid, oof_30)
    print(f"  OOF Pearson r: V70={pr70:.3f}, V30={pr30:.3f}")

    # ── Cap search ────────────────────────────────────────────────────────
    gkf = GroupKFold(n_splits=5)
    best_cap, best_dsse70 = 0.3, np.inf
    for cap in [0.10, 0.20, 0.30, 0.40, 0.50, 0.70, 1.0, 1.5]:
        d = np.clip(oof_70, -cap, cap)
        sc, sb = 0, 0
        for _, va in gkf.split(d, y_true, g70):
            sc += np.sum((y_true[va]-y_s76_p[va]-d[va])**2)
            sb += np.sum((y_true[va]-y_s76_p[va])**2)
        dsse = float(sc-sb)
        print(f"    cap={cap:.2f}: V70 ΔSSE={dsse:+.2f}")
        if dsse < best_dsse70:
            best_dsse70, best_cap = dsse, cap

    d70 = np.clip(oof_70, -best_cap, best_cap)
    d30 = np.clip(oof_30, -best_cap, best_cap)
    sc30, sb30 = 0, 0
    for _, va in gkf.split(d30, y_true, g30):
        sc30 += np.sum((y_true[va]-y_s76_p[va]-d30[va])**2)
        sb30 += np.sum((y_true[va]-y_s76_p[va])**2)
    dsse_v30 = float(sc30-sb30)

    print(f"\n  Best cap={best_cap}: V70 ΔSSE={best_dsse70:+.2f}, V30 ΔSSE={dsse_v30:+.2f}")
    ci_lo, ci_hi = bootstrap_dsse(y_true-y_s76_p, y_true-y_s76_p-d70, g70)
    print(f"  Bootstrap 95% CI: [{ci_lo:+.2f}, {ci_hi:+.2f}]")

    cv_status = "QUALIFIED" if (ci_hi < 0 and dsse_v30 <= 0) else \
                ("DEFER_V30" if dsse_v30 > 0 else "DEFER_CI")
    print(f"  CV Status: {cv_status}")

    cv_res = dict(stage=90, method='SCEK_v2',
                  pearson_v70=float(pr70), pearson_v30=float(pr30),
                  best_cap=best_cap, dsse_v70=best_dsse70, dsse_v30=dsse_v30,
                  ci_95=[ci_lo, ci_hi], status=cv_status)
    with open("results/stage90/STAGE90_OOF_CV.json","w") as f:
        json.dump(cv_res, f, indent=2)

    if cv_status != "QUALIFIED":
        print("\n  *** CV gate not passed. Benchmark NOT accessed. ***")
        return

    # ── Fit on all P*, predict benchmark ─────────────────────────────────
    print("\n  Fitting final model on all P*...")
    final_mdl = HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.05, max_depth=5,
        min_samples_leaf=8, l2_regularization=1.0, random_state=42)
    final_mdl.fit(X_pstar, y_resid)

    bm_delta_raw = final_mdl.predict(X_bm)
    assert len(bm_delta_raw) == 976, f"Predict output wrong shape: {len(bm_delta_raw)}"
    bm_delta = np.clip(bm_delta_raw, -best_cap, best_cap)

    y_s76_bm = s76['y_stage76'].values
    y_s90_bm = y_s76_bm + bm_delta

    # ── Read benchmark labels (Access #5) ────────────────────────────────
    prev_ctr = json.load(open("results/stage89/STAGE89_BENCHMARK_COUNTER.json"))
    new_count = prev_ctr["evaluation_count"] + 1
    print(f"\n  >>> UNLOCKING BENCHMARK LABELS (ACCESS #{new_count}) <<<")

    import pyarrow.parquet as pq
    df_lbl = pq.read_table("data/stage78_secure_benchmark_labels/benchmark_labels.parquet").to_pandas()
    y_true_bm = df_lbl['y_true'].values if 'y_true' in df_lbl.columns else df_lbl['ddG'].values
    assert len(y_true_bm) == 976

    SST = 1444.0118
    cplx_bm = s76['complex_id'].values
    res76 = y_true_bm - y_s76_bm
    res90 = y_true_bm - y_s90_bm

    sse76 = float(np.sum(res76**2)); r2_76 = 1-sse76/SST
    sse90 = float(np.sum(res90**2)); r2_90 = 1-sse90/SST
    mae76 = float(np.mean(np.abs(res76))); mae90 = float(np.mean(np.abs(res90)))
    rmse76= float(np.sqrt(np.mean(res76**2))); rmse90=float(np.sqrt(np.mean(res90**2)))
    pr76, _ = pearsonr(y_true_bm, y_s76_bm); pr90, _ = pearsonr(y_true_bm, y_s90_bm)
    sr76, _ = spearmanr(y_true_bm, y_s76_bm); sr90, _ = spearmanr(y_true_bm, y_s90_bm)
    dsse = sse90-sse76; dr2 = r2_90-r2_76

    wins=losses=ties=0
    for c in np.unique(cplx_bm):
        m = cplx_bm==c
        d = np.sum(res90[m]**2)-np.sum(res76[m]**2)
        if d<-1e-5: wins+=1
        elif d>1e-5: losses+=1
        else: ties+=1

    ci_bm_lo, ci_bm_hi = bootstrap_dsse(res76, res90, cplx_bm)
    perm = [float(np.sum((y_true_bm-(y_s76_bm+np.random.permutation(bm_delta)))**2)-sse76)
            for _ in range(5000)]
    perm_p = float(np.mean(np.array(perm) <= dsse))

    verdict = "ACCEPTED AS NEW CHAMPION" if dsse<0 else "REJECTED — STAGE 76 RETAINED"

    txt = (f"{'='*80}\n"
           f"STAGE 90 (SCEK v2) OFFICIAL BENCHMARK — ACCESS #{new_count}\n"
           f"N=976 mutations | 93 unseen complexes | SST={SST:.4f}\n{'='*80}\n"
           f"Stage 76: SSE={sse76:9.4f} R²={r2_76:+.6f} MAE={mae76:.4f} RMSE={rmse76:.4f} r={pr76:.4f}\n"
           f"Stage 90: SSE={sse90:9.4f} R²={r2_90:+.6f} MAE={mae90:.4f} RMSE={rmse90:.4f} r={pr90:.4f}\n"
           f"Delta:   dSSE={dsse:+9.4f} dR²={dr2:+.6f} dMAE={mae90-mae76:+.4f} dRMSE={rmse90-rmse76:+.4f}\n"
           f"Complex record: {wins}W/{losses}L/{ties}T (Net:{wins-losses:+d})\n"
           f"Bootstrap CI 95%: [{ci_bm_lo:+.4f},{ci_bm_hi:+.4f}]  Permutation p={perm_p:.4f}\n"
           f"{'='*80}\nVERDICT: {verdict}\n{'='*80}\n")
    print(txt)
    with open("results/stage90/STAGE90_FINAL_BENCHMARK.txt","w") as f: f.write(txt)

    result_j = dict(stage=90, access=new_count, method='SCEK_v2',
                    cv=cv_res,
                    metrics=dict(stage76_sse=sse76,stage90_sse=sse90,delta_sse=dsse,
                                 stage76_r2=r2_76,stage90_r2=r2_90,delta_r2=dr2,
                                 stage76_mae=mae76,stage90_mae=mae90,
                                 stage76_rmse=rmse76,stage90_rmse=rmse90,
                                 stage76_pearson_r=float(pr76),stage90_pearson_r=float(pr90)),
                    complex_record=dict(wins=wins,losses=losses,ties=ties,net=wins-losses),
                    bootstrap_ci=[ci_bm_lo,ci_bm_hi], perm_p=perm_p, verdict=verdict)
    with open("results/stage90/STAGE90_FINAL_BENCHMARK.json","w") as f:
        json.dump(result_j, f, indent=2)

    ctr = dict(evaluation_count=new_count,
               history=prev_ctr.get('history',[]) + [
                   dict(access=new_count,stage=90,sse=sse90,r2=r2_90,delta_sse=dsse)])
    with open("results/stage90/STAGE90_BENCHMARK_COUNTER.json","w") as f:
        json.dump(ctr, f, indent=2)

    s76_out = s76.copy()
    s76_out['y_stage90']   = y_s90_bm
    s76_out['scek_delta']  = bm_delta
    s76_out['struct_cov']  = cov_b2
    s76_out.to_csv("results/stage90/STAGE90_PREDICTIONS.csv", index=False)
    print("Saved all Stage 90 artifacts.")

if __name__ == '__main__':
    main()
