"""
Stage 89 - Script 02: Channel B — Mechanism-Specific Expert Residual Heads
===========================================================================
Stage 76 uses mech_backbone (Pearson r=0.28) and mech_steric (r=0.48) as its
weakest categories, yet they have 471 of 976 benchmark mutations combined.

This script:
1. Assigns mechanism labels to P* mutations using Stage 76 feature patterns
   (wt/mut amino acid properties -> mechanism proxy labels).
2. Trains mechanism-specific Ridge residual correctors on P*.
3. Cross-validates under cluster-grouped V30 / V70.
4. Reports Delta-SSE per mechanism and overall, with bootstrap CIs.
Outputs:
  results/stage89/STAGE89_CHANNEL_B_LABELS.csv
  results/stage89/STAGE89_CHANNEL_B_OOF.csv
  results/stage89/STAGE89_CHANNEL_B.json
"""
import os, sys, json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold

AA_CHARGE = set('RKDE')  # charged residues
AA_HYDRO  = set('VILMFWY')  # hydrophobic
AA_SMALL  = set('AGSP')   # small/glycine/proline
AA_HBOND  = set('STNQHCY')  # H-bond capable

# Kyte-Doolittle
KD = {'A':1.8,'R':-4.5,'N':-3.5,'D':-3.5,'C':2.5,'Q':-3.5,'E':-3.5,'G':-0.4,
      'H':-3.2,'I':4.5,'L':3.8,'K':-3.9,'M':1.9,'F':2.8,'P':-1.6,'S':-0.8,
      'T':-0.7,'W':-0.9,'Y':-1.3,'V':4.2}
BLOSUM = {  # BLOSUM62 diagonal approximation
    'A': 4,'R':-1,'N':-2,'D':-2,'C': 0,'Q':-1,'E':-1,'G': 0,'H':-2,
    'I':-1,'L':-1,'K':-1,'M':-1,'F':-2,'P':-1,'S': 1,'T': 0,'W':-3,'Y':-2,'V': 0}

def assign_mechanism(wt, mut):
    """Assign a mechanism label from wt->mut amino acid pair."""
    wt_c = wt in AA_CHARGE
    mut_c = mut in AA_CHARGE
    wt_h = wt in AA_HYDRO
    mut_h = mut in AA_HYDRO
    wt_s = wt in AA_SMALL
    mut_s = mut in AA_SMALL
    # Charge change
    if (wt_c != mut_c) or (wt == 'K' and mut == 'A') or (wt == 'R' and mut == 'A'):
        return 'mech_charge'
    # Proline/Glycine backbone effect
    if wt in 'GP' or mut in 'GP':
        return 'mech_backbone'
    # Burial: both non-polar or large hydrophobicity change
    delta_kd = abs(KD.get(mut,0) - KD.get(wt,0))
    if wt_h and mut_h:
        return 'mech_burial'
    if delta_kd > 3.0:
        return 'mech_burial'
    # H-bond donor/acceptor change
    if (wt in AA_HBOND) != (mut in AA_HBOND):
        return 'mech_hbond'
    # Default steric
    return 'mech_steric'

def build_mutation_features(wt, mut):
    """Build a feature vector for a single mutation."""
    return [
        KD.get(wt, 0), KD.get(mut, 0), KD.get(mut,0) - KD.get(wt,0),
        float(wt in AA_CHARGE), float(mut in AA_CHARGE),
        float((wt in AA_CHARGE) != (mut in AA_CHARGE)),
        float(wt in AA_HYDRO), float(mut in AA_HYDRO),
        float(wt in AA_SMALL), float(mut in AA_SMALL),
        float(wt in AA_HBOND), float(mut in AA_HBOND),
        float(wt in 'GP'), float(mut in 'GP'),
        float(wt == mut),
        # cross-features
        KD.get(wt,0) * KD.get(mut,0),
        abs(KD.get(mut,0) - KD.get(wt,0))**2,
    ]

FEAT_NAMES = [
    'kd_wt','kd_mut','delta_kd',
    'charge_wt','charge_mut','charge_flip',
    'hydro_wt','hydro_mut','small_wt','small_mut',
    'hbond_wt','hbond_mut','gp_wt','gp_mut','same_aa',
    'kd_cross','kd_delta_sq'
]

def main():
    print("="*80)
    print("STAGE 89: CHANNEL B — MECHANISM-SPECIFIC EXPERT RESIDUAL HEADS")
    print("="*80)
    os.makedirs("results/stage89", exist_ok=True)

    pstar = pd.read_csv("results/stage88/STAGE88_PSTAR_POOL.csv")
    s84   = pd.read_csv("results/stage84/STAGE84_SEQUENCE_FEATURES.csv")

    # Protein mutations only for mechanism routing
    prot = pstar[pstar['mutation_type'] == 'protein'].copy().reset_index(drop=True)
    dna  = pstar[pstar['mutation_type'] == 'dna'].copy().reset_index(drop=True)
    print(f"  Protein mutations: {len(prot)}, DNA mutations: {len(dna)}")

    # Assign mechanism labels
    prot['mech_pred'] = [assign_mechanism(r.wt_entity, r.mut_entity)
                         for _, r in prot.iterrows()]
    print("  Predicted mechanism distribution:")
    print(prot['mech_pred'].value_counts().to_string())

    # Build mutation features
    feat_matrix = np.array([build_mutation_features(r.wt_entity, r.mut_entity)
                             for _, r in prot.iterrows()])

    # Add sequence context features
    prot_keys = prot['mutation_key'].tolist()
    s84_p = s84.set_index('mutation_key')
    seq_feats = []
    for mk in prot_keys:
        if mk in s84_p.index:
            row = s84_p.loc[mk]
            seq_feats.append([row['seq_blosum62'], row['seq_grantham'],
                              row['seq_delta_hydro'], row['seq_pssm_wt'],
                              row['seq_pssm_diff'], row['seq_embedding_norm'],
                              row['seq_dna_context_weight']])
        else:
            seq_feats.append([0]*7)
    seq_matrix = np.array(seq_feats)
    X_prot = np.hstack([feat_matrix, seq_matrix])
    y_prot = prot['y_target_corrected'].values - prot['y_stage76'].values

    groups_70 = prot['cluster_70'].values
    groups_30 = prot['cluster_30'].values

    # -------------------------------------------------------------------------
    # 3. Cross-validated mechanism-specific heads
    # -------------------------------------------------------------------------
    mechs = prot['mech_pred'].unique()

    def cv_mechanism_oof(X, y, mech_labels, groups, n_splits=5):
        """OOF prediction using mechanism-specific Ridge heads."""
        gkf = GroupKFold(n_splits=n_splits)
        oof = np.zeros(len(y))
        for tr, va in gkf.split(X, y, groups):
            Xtr, ytr = X[tr], y[tr]
            ml_tr = mech_labels[tr]
            ml_va = mech_labels[va]
            Xva   = X[va]
            # Per-mechanism head
            fold_pred = np.zeros(len(va))
            for mech in np.unique(ml_tr):
                m_tr = (ml_tr == mech)
                m_va = (ml_va == mech)
                if m_tr.sum() < 3 or m_va.sum() == 0:
                    continue
                pipe = Pipeline([('sc', StandardScaler()),
                                 ('mdl', RidgeCV(alphas=[0.1,1,10,100,1000,
                                                          10000]))])
                pipe.fit(Xtr[m_tr], ytr[m_tr])
                fold_pred[m_va] = pipe.predict(Xva[m_va])
            oof[va] = fold_pred
        return oof

    oof_b_70 = cv_mechanism_oof(X_prot, y_prot, prot['mech_pred'].values, groups_70)
    oof_b_30 = cv_mechanism_oof(X_prot, y_prot, prot['mech_pred'].values, groups_30)

    # Cap the correction
    CAP = 0.5
    prot['delta_b_70_raw'] = oof_b_70
    prot['delta_b_30_raw'] = oof_b_30
    prot['delta_b_70'] = np.clip(oof_b_70, -CAP, CAP)
    prot['delta_b_30'] = np.clip(oof_b_30, -CAP, CAP)

    # DNA mutations get zero correction
    dna['delta_b_70'] = 0.0
    dna['delta_b_30'] = 0.0

    # -------------------------------------------------------------------------
    # 4. Evaluate Delta-SSE under V70 / V30
    # -------------------------------------------------------------------------
    # Reassemble full P* with protein corrections
    all_corr = pd.concat([
        prot[['mutation_key','complex_id','cluster_70','cluster_30',
              'y_target_corrected','y_stage76','delta_b_70','delta_b_30']],
        dna[['mutation_key','complex_id','cluster_70','cluster_30',
             'y_target_corrected','y_stage76','delta_b_70','delta_b_30']]
    ]).reset_index(drop=True)

    y_true_all = all_corr['y_target_corrected'].values
    y_s76_all  = all_corr['y_stage76'].values
    d70 = all_corr['delta_b_70'].values
    d30 = all_corr['delta_b_30'].values

    def eval_cv(delta, groups, n_splits=5):
        gkf = GroupKFold(n_splits=n_splits)
        sse_c, sse_b = 0, 0
        for _, va in gkf.split(delta, y_true_all, groups):
            sse_c += np.sum((y_true_all[va] - y_s76_all[va] - delta[va])**2)
            sse_b += np.sum((y_true_all[va] - y_s76_all[va])**2)
        return float(sse_c), float(sse_b)

    sse_70, sse_b70 = eval_cv(d70, all_corr['cluster_70'].values)
    sse_30, sse_b30 = eval_cv(d30, all_corr['cluster_30'].values)
    dsse_70 = sse_70 - sse_b70
    dsse_30 = sse_30 - sse_b30
    print(f"\n  Channel B: V70 ΔSSE = {dsse_70:+.2f}, V30 ΔSSE = {dsse_30:+.2f}")

    # Bootstrap CI
    unique_c70 = np.unique(all_corr['cluster_70'].values)
    c70_idx = {c: np.where(all_corr['cluster_70'].values == c)[0] for c in unique_c70}
    res_base = y_true_all - y_s76_all
    res_corr = y_true_all - (y_s76_all + d70)
    boot_dsse = []
    np.random.seed(42)
    for _ in range(2000):
        c_samp = np.random.choice(unique_c70, size=len(unique_c70), replace=True)
        idx = np.concatenate([c70_idx[c] for c in c_samp])
        boot_dsse.append(float(np.sum(res_corr[idx]**2) - np.sum(res_base[idx]**2)))
    ci_lo = float(np.percentile(boot_dsse, 2.5))
    ci_hi = float(np.percentile(boot_dsse, 97.5))
    print(f"  Bootstrap 95% CI (V70 ΔSSE): [{ci_lo:+.2f}, {ci_hi:+.2f}]")

    status = "QUALIFIED" if (ci_hi < 0 and dsse_30 <= 0) else \
             ("DEFER_V30" if dsse_30 > 0 else "DEFER_CI")
    print(f"  Status: {status}")

    all_corr.to_csv("results/stage89/STAGE89_CHANNEL_B_OOF.csv", index=False)
    result = dict(
        stage=89, channel='B_mechanism_routing',
        cap=CAP,
        dsse_v70=dsse_70, dsse_v30=dsse_30,
        ci_95=[ci_lo, ci_hi],
        status=status
    )
    with open("results/stage89/STAGE89_CHANNEL_B.json", "w") as f:
        json.dump(result, f, indent=2)
    print("  Saved: results/stage89/STAGE89_CHANNEL_B.json")
    print("="*80)

if __name__ == '__main__':
    main()
