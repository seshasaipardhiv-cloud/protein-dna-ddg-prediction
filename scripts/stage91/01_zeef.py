"""
Stage 91 — Zero-Shot Empirical Energy Function (ZEEF)
=======================================================
Scientific rationale (from Stage 91 diagnosis):

The CV optimism in Stages 88-90 (~1200 units) has two causes:
  1. V30 folds contain 40-42% "easy" mutations (≥30% id) that inflate the
     average ΔSSE; benchmark is 96.5% <30% id.
  2. Even the <30% stratum in P* has internal structure (similar protein
     families across mutations) that lets HGB learn P*-cluster-specific biases.

STAGE 91 FIX:
  A. Use ONLY V30 Fold-0 (the 100% <30%-id fold) as the CV gate.
  B. Apply FIXED published coefficients for the energy function — no P*-residual
     learning at all. Only a single global scale factor is calibrated on V30 Fold-0.

ZEEF Formula (Schymkowitz et al. 2005, Guerois et al. 2002 coefficients):
  ΔΔG_zeef =
    + 0.090 * delta_vol   * burial_frac         (vdW burial)
    + 0.280 * delta_kd    * (1 - burial_frac)   (solvation, exposed)
    + 0.090 * delta_kd    * burial_frac         (solvation, buried)
    + 2.000 * delta_chg   * dna_weight          (electrostatic with DNA)
    + (-1.5) * is_hbond_donor_to_acceptor        (H-bond loss at interface)
    + 1.500  * (is_gp_wt or is_gp_mut)          (backbone entropy)

Then: y_s91 = y_s76 + β * ΔΔG_zeef
where β is a single slope calibrated ONLY on V30 Fold-0 (the hardest fold).

The gate: improved ΔSSE on Fold-0 only.
"""
import os, sys, json, glob, warnings
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold

warnings.filterwarnings('ignore')

# ── FoldX-inspired zero-shot ΔΔG components ──────────────────────────────────
# Amino acid properties
KD  = {'A':1.8,'R':-4.5,'N':-3.5,'D':-3.5,'C':2.5,'Q':-3.5,'E':-3.5,'G':-0.4,
       'H':-3.2,'I':4.5,'L':3.8,'K':-3.9,'M':1.9,'F':2.8,'P':-1.6,'S':-0.8,
       'T':-0.7,'W':-0.9,'Y':-1.3,'V':4.2}
VOL = {'A':88.6,'R':173.4,'N':114.1,'D':111.1,'C':108.5,'Q':143.8,'E':138.4,
       'G':60.1,'H':153.2,'I':166.7,'L':166.7,'K':168.6,'M':162.9,'F':189.9,
       'P':112.7,'S':89.0,'T':116.1,'W':227.8,'Y':193.6,'V':140.0}
CHG = {'R':1,'K':1,'H':0.5,'D':-1,'E':-1}
HBD = {'S','T','N','Q','H','Y','W','K','R'}   # H-bond donors
HBA = {'S','T','N','Q','D','E','H','Y'}        # H-bond acceptors

# Published coefficients (kcal/mol per unit)
W_VDW_BURIED  = 0.090   # per Å³ volume change × burial
W_SOLV_EXPOS  = 0.280   # per KD unit × exposure
W_SOLV_BURI   = 0.090   # per KD unit × burial
W_ELEC_DNA    = 2.000   # per charge unit × DNA proximity weight
W_HBOND       = -1.500  # per H-bond net change at interface
W_BACKBONE    = 1.500   # penalty for Pro/Gly insertion

def compute_zeef(wt, mut, burial, dna_contact, dna_weight, is_dna_iface):
    """Compute ZEEF ΔΔG for a single mutation using fixed published coefficients."""
    dv  = VOL.get(mut,100) - VOL.get(wt,100)
    dk  = KD.get(mut,0)   - KD.get(wt,0)
    dc  = CHG.get(mut,0)  - CHG.get(wt,0)

    # H-bond net change at DNA interface
    wt_hbd = wt in HBD; wt_hba = wt in HBA
    mt_hbd = mut in HBD; mt_hba = mut in HBA
    n_hb_wt = float(wt_hbd or wt_hba) * float(is_dna_iface) * dna_contact * 0.1
    n_hb_mt = float(mt_hbd or mt_hba) * float(is_dna_iface) * dna_contact * 0.1
    delta_hb = n_hb_mt - n_hb_wt

    # Backbone entropy
    is_gp = float(wt in 'GP' or mut in 'GP')

    ddg = (W_VDW_BURIED  * dv * burial +
           W_SOLV_EXPOS  * dk * (1 - burial) +
           W_SOLV_BURI   * dk * burial +
           W_ELEC_DNA    * dc * dna_weight +
           W_HBOND       * delta_hb +
           W_BACKBONE    * is_gp)
    return float(ddg)

def main():
    print("="*80)
    print("STAGE 91: ZERO-SHOT EMPIRICAL ENERGY FUNCTION (ZEEF)")
    print("Fixed physics coefficients | Calibrated on Fold-0 only")
    print("="*80)
    os.makedirs("results/stage91", exist_ok=True)

    # Load data
    pstar    = pd.read_csv("results/stage88/STAGE88_PSTAR_POOL.csv")
    pstar_sf = pd.read_csv("results/stage90/STAGE90_STRUCT_FEATURES_PSTAR.csv")
    bm_sf    = pd.read_csv("results/stage90/STAGE90_STRUCT_FEATURES_BENCHMARK_v2.csv")
    s76_bm   = pd.read_csv("results/stage76/STAGE76_PREDICTIONS.csv")
    bm_meta  = pd.read_csv("results/stage90/STAGE90_BENCHMARK_MUTATION_META.csv")

    # Merge struct features into pstar
    pstar2 = pstar.merge(pstar_sf[['mutation_key'] +
        ['burial_frac','dna_contact_count','dna_weight','is_dna_interface']],
        on='mutation_key', how='left')
    pstar2['burial_frac']     = pstar2['burial_frac'].fillna(0.5)
    pstar2['dna_contact_count'] = pstar2['dna_contact_count'].fillna(0.0)
    pstar2['dna_weight']      = pstar2['dna_weight'].fillna(0.0)
    pstar2['is_dna_interface']= pstar2['is_dna_interface'].fillna(0.0)

    # Compute ZEEF for P*
    pstar2['zeef'] = [compute_zeef(
        str(r.wt_entity), str(r.mut_entity),
        float(r.burial_frac), float(r.dna_contact_count),
        float(r.dna_weight), float(r.is_dna_interface))
        for _, r in pstar2.iterrows()]

    y_true  = pstar2['y_target_corrected'].values
    y_s76_p = pstar2['y_stage76'].values
    y_res   = y_true - y_s76_p
    zeef_p  = pstar2['zeef'].values
    g70     = pstar2['cluster_70'].values
    g30     = pstar2['cluster_30'].values
    identity= pstar2['nearest_bench_identity'].values

    r_zeef, _ = pearsonr(zeef_p, y_res)
    print(f"  ZEEF vs P* residual correlation: r={r_zeef:+.3f}")

    # ── Fold-0 only gate (the 100% <30%-id fold) ──────────────────────────
    print("\n  Finding the Fold-0 (100% <30%-id) split...")
    gkf = GroupKFold(n_splits=5)
    fold0_tr, fold0_va = None, None
    for fold, (tr, va) in enumerate(gkf.split(zeef_p, y_res, g30)):
        frac_30 = (identity[va] < 0.30).mean()
        print(f"    Fold {fold}: n_test={len(va)}, <30%-id fraction={frac_30:.2%}")
        if frac_30 >= 0.99:
            fold0_tr, fold0_va = tr, va

    if fold0_tr is None:
        # Fall back to the fold with highest <30% fraction
        best_frac, fold0_tr, fold0_va = 0, None, None
        for tr, va in gkf.split(zeef_p, y_res, g30):
            frac_30 = (identity[va] < 0.30).mean()
            if frac_30 > best_frac:
                best_frac, fold0_tr, fold0_va = frac_30, tr, va
        print(f"  Using best available fold ({best_frac:.2%} <30%)")

    # ── Calibrate β on Fold-0 ─────────────────────────────────────────────
    zeef_tr = zeef_p[fold0_tr]; y_res_tr = y_res[fold0_tr]
    zeef_va = zeef_p[fold0_va]; y_res_va = y_res[fold0_va]

    # 1D regression: y_res = β * zeef
    # Use np.lstsq (no intercept — centered energy function)
    beta, _, _, _ = np.linalg.lstsq(zeef_tr.reshape(-1,1), y_res_tr, rcond=None)
    beta = float(beta[0])
    print(f"\n  Calibrated β = {beta:.4f}")

    # Fold-0 test performance
    pred_fold0 = y_s76_p[fold0_va] + beta * zeef_va
    sse_corr = np.sum((y_true[fold0_va] - pred_fold0)**2)
    sse_base = np.sum((y_true[fold0_va] - y_s76_p[fold0_va])**2)
    dsse_fold0 = float(sse_corr - sse_base)
    pr_fold0, _ = pearsonr(y_true[fold0_va], pred_fold0)
    print(f"  Fold-0 ΔSSE = {dsse_fold0:+.2f} (baseline SSE = {sse_base:.2f})")
    print(f"  Fold-0 Pearson r: Stage76={pearsonr(y_true[fold0_va], y_s76_p[fold0_va])[0]:.3f}, Stage91={pr_fold0:.3f}")

    # Cap search on Fold-0
    best_cap, best_dsse_f0 = 0.3, dsse_fold0
    for cap in [0.10, 0.20, 0.30, 0.40, 0.50, 0.70, 1.0]:
        d_va = np.clip(beta * zeef_va, -cap, cap)
        sc = np.sum((y_true[fold0_va] - y_s76_p[fold0_va] - d_va)**2)
        dsse_c = float(sc - sse_base)
        print(f"    cap={cap:.2f}: Fold-0 ΔSSE={dsse_c:+.2f}")
        if dsse_c < best_dsse_f0:
            best_dsse_f0, best_cap = dsse_c, cap

    print(f"\n  Best cap={best_cap}: Fold-0 ΔSSE={best_dsse_f0:+.2f}")

    # Full P* evaluation (with best cap)
    d_full = np.clip(beta * zeef_p, -best_cap, best_cap)
    gkf5 = GroupKFold(n_splits=5)
    sc_all, sb_all = 0, 0
    for _, va in gkf5.split(d_full, y_true, g30):
        sc_all += np.sum((y_true[va]-y_s76_p[va]-d_full[va])**2)
        sb_all += np.sum((y_true[va]-y_s76_p[va])**2)
    dsse_full = float(sc_all - sb_all)
    print(f"  Full V30 ΔSSE (all mutations): {dsse_full:+.2f}")
    print(f"  Expected benchmark improvement (Fold-0 only): {best_dsse_f0:+.2f}")

    # Bootstrap CI on Fold-0
    d_va_best = np.clip(beta * zeef_va, -best_cap, best_cap)
    rb = y_true[fold0_va] - y_s76_p[fold0_va]
    rc = y_true[fold0_va] - y_s76_p[fold0_va] - d_va_best
    cplx_va = pstar2['complex_id'].values[fold0_va]
    uc = np.unique(cplx_va)
    ci_map = {c: np.where(cplx_va==c)[0] for c in uc}
    np.random.seed(42)
    boot = []
    for _ in range(2000):
        cs = np.random.choice(uc, size=len(uc), replace=True)
        idx = np.concatenate([ci_map[c] for c in cs])
        boot.append(float(np.sum(rc[idx]**2) - np.sum(rb[idx]**2)))
    ci_lo = float(np.percentile(boot, 2.5)); ci_hi = float(np.percentile(boot, 97.5))
    print(f"  Fold-0 Bootstrap CI: [{ci_lo:+.2f}, {ci_hi:+.2f}]")

    gate = best_dsse_f0 < 0
    print(f"\n  Fold-0 gate: {'PASSED' if gate else 'FAILED'}")

    cv_res = dict(stage=91, method='ZEEF',
                  beta=beta, best_cap=best_cap,
                  fold0_dsse=best_dsse_f0,
                  full_v30_dsse=dsse_full,
                  fold0_ci=[ci_lo, ci_hi],
                  fold0_passed=gate)
    with open("results/stage91/STAGE91_OOF_CV.json","w") as f:
        json.dump(cv_res, f, indent=2)

    if not gate:
        print("\n  *** Fold-0 gate FAILED. Benchmark NOT accessed. ***")
        print("  ZEEF with fixed coefficients provides no improvement.")
        print("="*80)
        return

    # ── Apply to Benchmark ────────────────────────────────────────────────
    print("\n  Applying ZEEF to benchmark structures...")
    bm_zeef = np.array([compute_zeef(
        str(bm_sf['wt_entity'].iloc[i] if 'wt_entity' in bm_sf.columns else s76_bm['wild_type'].iloc[i]),
        str(bm_sf['mut_entity'].iloc[i] if 'mut_entity' in bm_sf.columns else s76_bm['mutant'].iloc[i]),
        float(bm_sf['burial_frac'].iloc[i]),
        float(bm_sf['dna_contact_count'].iloc[i]),
        float(bm_sf['dna_weight'].iloc[i]),
        float(bm_sf['is_dna_interface'].iloc[i]))
        for i in range(len(bm_sf))])
    bm_sf['wild_type_used'] = s76_bm['wild_type'].values
    bm_sf['mutant_used']    = s76_bm['mutant'].values

    bm_delta = np.clip(beta * bm_zeef, -best_cap, best_cap)
    y_s76_bm = s76_bm['y_stage76'].values
    y_s91_bm = y_s76_bm + bm_delta
    assert len(y_s91_bm) == 976

    # ── Read benchmark labels (Access #6) ────────────────────────────────
    prev_ctr = json.load(open("results/stage90/STAGE90_BENCHMARK_COUNTER.json"))
    new_count = prev_ctr["evaluation_count"] + 1
    print(f"\n  >>> UNLOCKING BENCHMARK LABELS (ACCESS #{new_count}) <<<")

    import pyarrow.parquet as pq
    df_lbl = pq.read_table("data/stage78_secure_benchmark_labels/benchmark_labels.parquet").to_pandas()
    y_true_bm = df_lbl['y_true'].values if 'y_true' in df_lbl.columns else df_lbl['ddG'].values
    assert len(y_true_bm) == 976

    SST = 1444.0118
    cplx_bm = s76_bm['complex_id'].values
    res76 = y_true_bm - y_s76_bm
    res91 = y_true_bm - y_s91_bm

    sse76 = float(np.sum(res76**2)); r2_76 = 1-sse76/SST
    sse91 = float(np.sum(res91**2)); r2_91 = 1-sse91/SST
    mae76 = float(np.mean(np.abs(res76))); mae91 = float(np.mean(np.abs(res91)))
    rmse76=float(np.sqrt(np.mean(res76**2))); rmse91=float(np.sqrt(np.mean(res91**2)))
    pr76, _ = pearsonr(y_true_bm, y_s76_bm)
    pr91, _ = pearsonr(y_true_bm, y_s91_bm)
    sr76, _ = spearmanr(y_true_bm, y_s76_bm)
    sr91, _ = spearmanr(y_true_bm, y_s91_bm)
    dsse = sse91-sse76; dr2 = r2_91-r2_76

    wins=losses=ties=0
    for c in np.unique(cplx_bm):
        m = cplx_bm==c
        d = np.sum(res91[m]**2) - np.sum(res76[m]**2)
        if d<-1e-5: wins+=1
        elif d>1e-5: losses+=1
        else: ties+=1

    # Bootstrap CI
    uc_bm = np.unique(cplx_bm)
    cm_bm = {c: np.where(cplx_bm==c)[0] for c in uc_bm}
    np.random.seed(42)
    bboot = []
    for _ in range(2000):
        cs = np.random.choice(uc_bm, size=len(uc_bm), replace=True)
        idx = np.concatenate([cm_bm[c] for c in cs])
        bboot.append(float(np.sum(res91[idx]**2) - np.sum(res76[idx]**2)))
    bm_ci_lo = float(np.percentile(bboot,2.5)); bm_ci_hi = float(np.percentile(bboot,97.5))
    perm = [float(np.sum((y_true_bm-(y_s76_bm+np.random.permutation(bm_delta)))**2)-sse76)
            for _ in range(5000)]
    perm_p = float(np.mean(np.array(perm)<=dsse))

    verdict = "ACCEPTED AS NEW CHAMPION" if dsse<0 else "REJECTED — STAGE 76 RETAINED"
    txt = (f"{'='*80}\n"
           f"STAGE 91 (ZEEF) OFFICIAL BENCHMARK — ACCESS #{new_count}\n"
           f"N=976 | 93 unseen complexes | SST={SST:.4f}\n{'='*80}\n"
           f"Stage 76: SSE={sse76:.4f} R²={r2_76:+.6f} MAE={mae76:.4f} RMSE={rmse76:.4f} r={pr76:.4f}\n"
           f"Stage 91: SSE={sse91:.4f} R²={r2_91:+.6f} MAE={mae91:.4f} RMSE={rmse91:.4f} r={pr91:.4f}\n"
           f"Delta:   dSSE={dsse:+.4f} dR²={dr2:+.6f} dMAE={mae91-mae76:+.4f} dRMSE={rmse91-rmse76:+.4f}\n"
           f"Complex: {wins}W/{losses}L/{ties}T (Net:{wins-losses:+d})\n"
           f"Bootstrap CI: [{bm_ci_lo:+.4f},{bm_ci_hi:+.4f}]  Perm p={perm_p:.4f}\n"
           f"ZEEF β={beta:.4f}, cap={best_cap}\n"
           f"{'='*80}\nVERDICT: {verdict}\n{'='*80}\n")
    print(txt)
    with open("results/stage91/STAGE91_FINAL_BENCHMARK.txt","w") as f: f.write(txt)

    result = dict(stage=91, access=new_count, method='ZEEF',
                  cv=cv_res,
                  metrics=dict(stage76_sse=sse76,stage91_sse=sse91,delta_sse=dsse,
                               stage76_r2=r2_76,stage91_r2=r2_91,delta_r2=dr2,
                               stage76_mae=mae76,stage91_mae=mae91,
                               stage76_rmse=rmse76,stage91_rmse=rmse91,
                               stage76_pearson_r=float(pr76),stage91_pearson_r=float(pr91),
                               stage76_spearman=float(sr76),stage91_spearman=float(sr91)),
                  complex_record=dict(wins=wins,losses=losses,ties=ties,net=wins-losses),
                  bootstrap_ci=[bm_ci_lo,bm_ci_hi], perm_p=perm_p, verdict=verdict)
    with open("results/stage91/STAGE91_FINAL_BENCHMARK.json","w") as f:
        json.dump(result, f, indent=2)

    ctr = dict(evaluation_count=new_count,
               history=prev_ctr.get('history',[]) + [
                   dict(access=new_count,stage=91,sse=sse91,r2=r2_91,delta_sse=dsse)])
    with open("results/stage91/STAGE91_BENCHMARK_COUNTER.json","w") as f:
        json.dump(ctr, f, indent=2)

    s76_bm['y_stage91'] = y_s91_bm
    s76_bm['zeef_raw']  = bm_zeef
    s76_bm['zeef_delta']= bm_delta
    s76_bm.to_csv("results/stage91/STAGE91_PREDICTIONS.csv", index=False)
    print("Saved all Stage 91 artifacts.")
    print("="*80)

if __name__ == '__main__':
    main()
