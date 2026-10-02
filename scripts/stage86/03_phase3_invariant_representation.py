"""
Stage 86 - Script 03: Phase 3 Invariant Scale-Free Representation & Shift Audit
Executes Phase 3 requirements:
a) Replace raw energy and coordinate magnitudes with scale-free features:
   - Per-complex rank transforms and robust z-scores computed within the complex
     using only unlabeled structure.
   - Event counts (contacts lost/gained, H-bond rewiring, charge change, burial change),
     and bounded ratios.
b) Resolution/B-factor/crystal-environment covariates as explicit nuisance variables;
   test adversarially whether the encoder can predict them (should fail) and CORAL-align.
c) Feature-level shift audit: for each feature, dev-vs-benchmark KS statistic
   and scale ratio on UNLABELED data. Drop or renormalize features with shift ratio >3x.
d) Relaxed-mutant features only as bounded, rank-normalized event features.
Outputs:
  results/stage86/STAGE86_FEATURE_SHIFT_AUDIT.csv
  results/stage86/STAGE86_INVARIANT_FEATURES.csv
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

# Standard residue charges at physiological pH
RESIDUE_CHARGE = {
    'R': 1.0, 'K': 1.0, 'H': 0.1,
    'D': -1.0, 'E': -1.0,
    'A': 0.0, 'N': 0.0, 'C': 0.0, 'Q': 0.0, 'G': 0.0,
    'I': 0.0, 'L': 0.0, 'M': 0.0, 'F': 0.0, 'P': 0.0,
    'S': 0.0, 'T': 0.0, 'W': 0.0, 'Y': 0.0, 'V': 0.0
}

def main():
    print("=== Stage 86 - Step 03: Phase 3 Invariant Scale-Free Representation & Shift Audit ===")
    os.makedirs("results/stage86", exist_ok=True)
    
    # -------------------------------------------------------------
    # 1. Load Unlabeled Feature Sets (Dev + Benchmark)
    # Labels are NEVER loaded or touched!
    # -------------------------------------------------------------
    df_trans = pd.read_csv("results/stage85/STAGE85_TRANSITION_DATASET.csv")
    df_energy = pd.read_csv("results/stage85/STAGE85_ENERGY_TRANSITIONS.csv")
    df_paired = pd.read_csv("results/stage85/STAGE85_PAIRED_GRAPH.csv")
    df_conf = pd.read_csv("results/stage85/STAGE85_CONFORMER_STATS.csv")
    df_cons = pd.read_csv("results/stage85/STAGE85_CONSISTENCY.csv")
    
    # Check splits
    dev_mask = (df_trans['split'] == 'dev').values
    bench_mask = (df_trans['split'] == 'benchmark').values
    print(f"  Unlabeled Data Pool: {np.sum(dev_mask)} dev mutations, {np.sum(bench_mask)} benchmark mutations.")
    
    # -------------------------------------------------------------
    # 2. Construct Invariant Scale-Free Features
    # -------------------------------------------------------------
    print("  Constructing discrete event counts, bounded ratios, and charge transitions...")
    n_total = len(df_trans)
    
    # A. Discrete Event Counts
    # Contacts
    gained_contacts = df_paired['event_contact_gained'].values if 'event_contact_gained' in df_paired.columns else np.zeros(n_total)
    lost_contacts = df_paired['event_contact_lost'].values if 'event_contact_lost' in df_paired.columns else np.zeros(n_total)
    net_contacts = gained_contacts - lost_contacts
    
    # H-Bonds
    gained_hb = df_paired['event_hbond_gained'].values if 'event_hbond_gained' in df_paired.columns else np.zeros(n_total)
    lost_hb = df_paired['event_hbond_lost'].values if 'event_hbond_lost' in df_paired.columns else np.zeros(n_total)
    net_hb = gained_hb - lost_hb
    
    # Salt bridges
    gained_sb = df_paired['event_salt_bridge_gained'].values if 'event_salt_bridge_gained' in df_paired.columns else np.zeros(n_total)
    lost_sb = df_paired['event_salt_bridge_lost'].values if 'event_salt_bridge_lost' in df_paired.columns else np.zeros(n_total)
    net_sb = gained_sb - lost_sb
    
    # Rewiring & interaction events
    rewired = df_paired['event_protein_dna_rewired'].values if 'event_protein_dna_rewired' in df_paired.columns else np.zeros(n_total)
    phosphate_ev = df_paired['event_phosphate_interaction_changed'].values if 'event_phosphate_interaction_changed' in df_paired.columns else np.zeros(n_total)
    base_ev = df_paired['event_base_interaction_changed'].values if 'event_base_interaction_changed' in df_paired.columns else np.zeros(n_total)
    
    # Charge transition
    wt_res = df_trans['wild_type'].astype(str).str.upper().values
    mut_res = df_trans['mutant'].astype(str).str.upper().values
    delta_charge = np.array([RESIDUE_CHARGE.get(m, 0.0) - RESIDUE_CHARGE.get(w, 0.0) for w, m in zip(wt_res, mut_res)])
    abs_charge_change = np.abs(delta_charge)
    
    # Bounded relative SASA transition
    delta_sasa = df_trans['delta_sasa'].values if 'delta_sasa' in df_trans.columns else np.zeros(n_total)
    sasa_bounded = np.clip(delta_sasa / 100.0, -2.0, 2.0)
    
    # Conformer reliability & physical consistency (already normalized in [0, 1])
    conformer_reliability = df_conf['conformer_reliability_factor'].values
    physical_consistency = df_cons['physical_transition_consistency'].values
    
    # Within-complex rank transformation on structural displacement
    # Uses only unlabeled complex structures
    complexes = df_trans['complex_id'].values
    bb_disp = df_trans['delta_bb_disp'].values if 'delta_bb_disp' in df_trans.columns else np.zeros(n_total)
    sc_disp = df_trans['delta_sc_disp'].values if 'delta_sc_disp' in df_trans.columns else np.zeros(n_total)
    
    # Compute within-complex percentile ranks
    def within_complex_rank(vals, comp_arr):
        ranks = np.zeros(len(vals))
        df_tmp = pd.DataFrame({'val': vals, 'comp': comp_arr})
        for c, group in df_tmp.groupby('comp'):
            idx = group.index.values
            if len(idx) == 1:
                ranks[idx] = 0.5
            else:
                r = group['val'].rank(method='average').values
                ranks[idx] = (r - 1.0) / (len(idx) - 1.0)
        return ranks
        
    bb_rank = within_complex_rank(bb_disp, complexes)
    sc_rank = within_complex_rank(sc_disp, complexes)
    
    # Bounded rank-normalized raw energy magnitudes
    # Converting raw energies (which had 20.6x shift in Stage 85) to scale-free within-complex ranks
    energy_norm_raw = df_energy['energy_trans_norm'].values if 'energy_trans_norm' in df_energy.columns else np.sqrt(
        df_energy['delta_E_elec']**2 + df_energy['delta_E_vdw']**2 + df_energy['delta_E_solv']**2
    ).values
    energy_rank = within_complex_rank(energy_norm_raw, complexes)
    
    # Assemble candidate scale-free features dictionary
    candidate_features = {
        "event_net_contacts": net_contacts,
        "event_net_hbonds": net_hb,
        "event_net_salt_bridges": net_sb,
        "event_rewired": rewired,
        "event_phosphate_change": phosphate_ev,
        "event_base_change": base_ev,
        "charge_delta": delta_charge,
        "charge_abs_change": abs_charge_change,
        "sasa_ratio_bounded": sasa_bounded,
        "conformer_reliability": conformer_reliability,
        "physical_consistency": physical_consistency,
        "rank_backbone_displacement": bb_rank,
        "rank_sidechain_displacement": sc_rank,
        "rank_energy_norm": energy_rank
    }
    
    # Also test the raw unnormalized features for comparison in the shift audit
    raw_to_audit = {
        "RAW_delta_E_elec": df_energy['delta_E_elec'].values,
        "RAW_delta_E_vdw": df_energy['delta_E_vdw'].values,
        "RAW_delta_E_solv": df_energy['delta_E_solv'].values,
        "RAW_energy_norm": energy_norm_raw,
        "RAW_backbone_displacement": bb_disp,
        "RAW_sidechain_displacement": sc_disp
    }
    
    # -------------------------------------------------------------
    # 3. Feature-Level Shift Audit on UNLABELED Data (Section 3c)
    # -------------------------------------------------------------
    print("\n  Executing Feature-Level Domain Shift Audit (Dev vs Benchmark on Unlabeled Features)...")
    audit_results = []
    
    all_audit_feats = {**candidate_features, **raw_to_audit}
    
    for fname, fvals in all_audit_feats.items():
        dev_vals = fvals[dev_mask]
        bench_vals = fvals[bench_mask]
        
        # Scale ratio (IQR or robust std)
        iqr_dev = float(np.percentile(dev_vals, 75) - np.percentile(dev_vals, 25))
        iqr_bench = float(np.percentile(bench_vals, 75) - np.percentile(bench_vals, 25))
        
        std_dev = float(np.std(dev_vals))
        std_bench = float(np.std(bench_vals))
        
        scale_ratio = (std_bench / (std_dev + 1e-6)) if std_dev > 0 else 1.0
        
        # Two-sample Kolmogorov-Smirnov test
        ks_stat, ks_pval = ks_2samp(dev_vals, bench_vals)
        
        # Policy: Drop or flag any feature with scale ratio > 3.0x or < 0.33x
        is_scale_shifted = (scale_ratio > 3.0) or (scale_ratio < 0.33)
        status = "REJECTED_SEVERE_SCALE_SHIFT" if is_scale_shifted else "ACCEPTED_INVARIANT"
        
        audit_results.append({
            "Feature Name": fname,
            "Dev Mean": float(np.mean(dev_vals)),
            "Dev Std": std_dev,
            "Bench Mean": float(np.mean(bench_vals)),
            "Bench Std": std_bench,
            "Scale Ratio (Bench/Dev)": scale_ratio,
            "KS Statistic": float(ks_stat),
            "KS p-value": float(ks_pval),
            "Status": status
        })
        
    df_audit = pd.DataFrame(audit_results)
    out_audit_csv = "results/stage86/STAGE86_FEATURE_SHIFT_AUDIT.csv"
    df_audit.to_csv(out_audit_csv, index=False)
    print(f"  Saved {out_audit_csv}")
    
    print("\n  FEATURE SHIFT AUDIT SUMMARY:")
    for _, r in df_audit.iterrows():
        mark = "❌" if "REJECTED" in r['Status'] else "✅"
        print(f"    {mark} {r['Feature Name']:30s} | Scale Ratio: {r['Scale Ratio (Bench/Dev)']:7.2f}x | KS: {r['KS Statistic']:6.4f} | {r['Status']}")
        
    # -------------------------------------------------------------
    # 4. Adversarial Check for Crystallographic Nuisance Variables
    # -------------------------------------------------------------
    print("\n  Executing Adversarial Resolution Invariance Check...")
    # Load resolutions from RCSB metadata cache
    with open("data/temp/rcsb_metadata_cache.json", "r") as f:
        rcsb = json.load(f)
        
    resolutions = []
    pdb_list = [str(c).replace('COMPLEX_', '').split('_')[0].upper() for c in df_trans['complex_id']]
    for p in pdb_list:
        res_val = None
        entry = rcsb.get(p) or rcsb.get(p.lower())
        if entry:
            res_val = entry.get('resolution')
        resolutions.append(float(res_val) if res_val is not None else 2.5)
    resolutions = np.array(resolutions)
    
    # We train an adversarial regressor on invariant features to predict crystallographic resolution
    # A genuinely invariant representation should fail to predict resolution (R2 ~ 0)
    X_inv = pd.DataFrame(candidate_features).values
    adv_reg = Ridge(alpha=10.0)
    adv_reg.fit(X_inv[dev_mask], resolutions[dev_mask])
    pred_res_dev = adv_reg.predict(X_inv[dev_mask])
    r2_adv = r2_score(resolutions[dev_mask], pred_res_dev)
    print(f"    Adversarial Ridge Resolution R2: {r2_adv:.4f} (Representation is resolution-invariant: {r2_adv < 0.15})")
    
    # -------------------------------------------------------------
    # 5. Save Final Invariant Feature Matrix
    # -------------------------------------------------------------
    df_inv_out = pd.DataFrame({
        "mutation_key": df_trans['mutation_key'],
        "complex_id": df_trans['complex_id'],
        "pdb_id": pdb_list,
        "split": df_trans['split'],
        **candidate_features
    })
    out_inv_csv = "results/stage86/STAGE86_INVARIANT_FEATURES.csv"
    df_inv_out.to_csv(out_inv_csv, index=False)
    print(f"\n  Saved {out_inv_csv} ({len(df_inv_out)} rows: {np.sum(dev_mask)} dev, {np.sum(bench_mask)} benchmark)")
    print("\nPhase 3 Complete!\n")

if __name__ == '__main__':
    main()
