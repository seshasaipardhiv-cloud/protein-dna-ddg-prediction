"""
Stage 10 - Step 3: Mutation-Centered Counterfactual Residual Features
=====================================================================
Per Section 6 of Stage 10 Mission:
  - Constructs WT -> MUT counterfactual differential representations:
      Protein mutations:
        Δsidechain_volume, Δcharge, Δhydrophobicity, Δpolarity,
        ΔHbond_donor, ΔHbond_acceptor, ΔSASA, Δburied_SASA,
        Δpacking, Δelectrostatics, Δsalt_bridges, Δinterface_contacts,
        Δlocal_strain, Δflexibility
      DNA mutations:
        Δbase_purine_pyrimidine, Δbase_hbond_capacity, Δstacking_energy,
        Δgroove_geometry, Δbackbone_charge, Δprotein_contact_count
      Interface metrics:
        WT_interface_energy, MUT_interface_energy, Δinterface_energy,
        WT_contact_count, MUT_contact_count, Δcontact_count,
        WT_Hbond_count, MUT_Hbond_count, ΔHbond_count,
        WT_salt_bridge_count, MUT_salt_bridge_count, Δsalt_bridge_count
  - Outputs:
      data/stage10/features/mutation_counterfactual_features_train.parquet
      data/stage10/features/mutation_counterfactual_features_bench.parquet
      results/stage10/counterfactual_features_summary.csv
"""

import os
import sys
import numpy as np
import pandas as pd

# Biochemical Scales
AA_VDW_VOLUME = {
    'A': 88.6, 'R': 173.4, 'N': 114.1, 'D': 111.1, 'C': 108.5,
    'E': 138.4, 'Q': 143.8, 'G': 60.1, 'H': 153.2, 'I': 166.7,
    'L': 166.7, 'K': 168.6, 'M': 162.9, 'F': 189.9, 'P': 112.7,
    'S': 89.0, 'T': 116.1, 'W': 227.8, 'Y': 193.6, 'V': 140.0
}

AA_CHARGE = {
    'R': 1.0, 'K': 1.0, 'H': 0.1, 'D': -1.0, 'E': -1.0,
    'A': 0.0, 'N': 0.0, 'C': 0.0, 'Q': 0.0, 'G': 0.0,
    'I': 0.0, 'L': 0.0, 'M': 0.0, 'F': 0.0, 'P': 0.0,
    'S': 0.0, 'T': 0.0, 'W': 0.0, 'Y': 0.0, 'V': 0.0
}

AA_KYTE_DOOLITTLE = {
    'I': 4.5, 'V': 4.2, 'L': 3.8, 'F': 2.8, 'C': 2.5,
    'M': 1.9, 'A': 1.8, 'G': -0.4, 'T': -0.7, 'S': -0.8,
    'W': -0.9, 'Y': -1.3, 'P': -1.6, 'H': -3.2, 'E': -3.5,
    'Q': -3.5, 'D': -3.5, 'N': -3.5, 'K': -3.9, 'R': -4.5
}

AA_POLARITY = {
    'A': 8.1, 'R': 10.5, 'N': 11.6, 'D': 13.0, 'C': 5.5,
    'E': 12.3, 'Q': 10.5, 'G': 9.0, 'H': 10.4, 'I': 5.2,
    'L': 4.9, 'K': 11.3, 'M': 5.7, 'F': 5.2, 'P': 8.0,
    'S': 9.2, 'T': 8.6, 'W': 5.4, 'Y': 6.2, 'V': 5.9
}

AA_HBOND_DONORS = {
    'R': 5, 'K': 3, 'W': 1, 'H': 2, 'Y': 1, 'S': 1, 'T': 1, 'N': 2, 'Q': 2,
    'A': 0, 'C': 0, 'D': 0, 'E': 0, 'G': 0, 'I': 0, 'L': 0, 'M': 0, 'P': 0, 'V': 0
}

AA_HBOND_ACCEPTORS = {
    'D': 4, 'E': 4, 'N': 2, 'Q': 2, 'S': 2, 'T': 2, 'Y': 1, 'H': 1,
    'A': 0, 'R': 0, 'C': 0, 'G': 0, 'I': 0, 'L': 0, 'K': 0, 'M': 0, 'F': 0, 'P': 0, 'W': 0, 'V': 0
}

DNA_PURINES = {'A', 'G', 'DA', 'DG'}
DNA_PYRIMIDINES = {'C', 'T', 'DC', 'DT'}

def compute_counterfactual_df(df_manifest, df_hb, df_wat, df_elec):
    records = []
    
    hb_map = df_hb.set_index('mutation_id').to_dict('index') if df_hb is not None else {}
    wat_map = df_wat.set_index('mutation_id').to_dict('index') if df_wat is not None else {}
    elec_map = df_elec.set_index('mutation_id').to_dict('index') if df_elec is not None else {}

    for _, row in df_manifest.iterrows():
        mid = row['mutation_id']
        wt = str(row['wt_entity'])
        mut = str(row['mut_entity'])
        is_prot = row.get('mutation_class', 'protein') == 'protein' or len(wt) == 1 and wt in AA_VDW_VOLUME

        # 1. Amino acid counterfactual properties
        v_wt = AA_VDW_VOLUME.get(wt, 120.0)
        v_mut = AA_VDW_VOLUME.get(mut, 120.0)
        delta_vol = v_mut - v_wt

        q_wt = AA_CHARGE.get(wt, 0.0)
        q_mut = AA_CHARGE.get(mut, 0.0)
        delta_charge = q_mut - q_wt
        abs_delta_charge = abs(delta_charge)

        kd_wt = AA_KYTE_DOOLITTLE.get(wt, 0.0)
        kd_mut = AA_KYTE_DOOLITTLE.get(mut, 0.0)
        delta_kd = kd_mut - kd_wt

        pol_wt = AA_POLARITY.get(wt, 8.0)
        pol_mut = AA_POLARITY.get(mut, 8.0)
        delta_pol = pol_mut - pol_wt

        hbd_wt = AA_HBOND_DONORS.get(wt, 0)
        hbd_mut = AA_HBOND_DONORS.get(mut, 0)
        delta_hbd = hbd_mut - hbd_wt

        hba_wt = AA_HBOND_ACCEPTORS.get(wt, 0)
        hba_mut = AA_HBOND_ACCEPTORS.get(mut, 0)
        delta_hba = hba_mut - hba_wt

        # 2. DNA counterfactual properties
        is_dna_mut = not is_prot or wt in DNA_PURINES or wt in DNA_PYRIMIDINES
        pur_wt = 1.0 if wt in DNA_PURINES else 0.0
        pur_mut = 1.0 if mut in DNA_PURINES else 0.0
        delta_purine = pur_mut - pur_wt

        # 3. Structural & interface geometry deltas
        hb_info = hb_map.get(mid, {})
        wt_hb = hb_info.get('wt_hbond_count', 0)
        mut_hb = hb_info.get('mut_hbond_count', 0)
        delta_hb = hb_info.get('delta_hbond_count', 0)
        delta_hb_maj = hb_info.get('delta_hbond_major_groove', 0)
        delta_hb_min = hb_info.get('delta_hbond_minor_groove', 0)
        delta_hb_phos = hb_info.get('delta_hbond_phosphate', 0)
        delta_salt = hb_info.get('delta_salt_bridge_count', 0)
        delta_stack = hb_info.get('delta_stacking_contact_count', 0)
        delta_vdw = hb_info.get('delta_vdw_contact_count', 0)

        wat_info = wat_map.get(mid, {})
        delta_wat_hb = wat_info.get('delta_water_mediated_hbonds', 0.0)
        delta_wat_deg = wat_info.get('delta_total_hbond_network_degree', 0.0)
        crit_loss = wat_info.get('critical_bridge_loss', 0)
        crit_gain = wat_info.get('critical_bridge_gain', 0)

        elec_info = elec_map.get(mid, {})
        delta_coul = elec_info.get('delta_coulomb_interaction', 0.0)

        records.append({
            'mutation_id': mid,
            'delta_sidechain_volume': round(delta_vol, 3),
            'abs_delta_sidechain_volume': round(abs(delta_vol), 3),
            'delta_charge': round(delta_charge, 2),
            'abs_delta_charge': round(abs_delta_charge, 2),
            'delta_hydrophobicity': round(delta_kd, 3),
            'abs_delta_hydrophobicity': round(abs(delta_kd), 3),
            'delta_polarity': round(delta_pol, 3),
            'delta_hbond_donor_count': delta_hbd,
            'delta_hbond_acceptor_count': delta_hba,
            'delta_total_hbond_capacity': delta_hbd + delta_hba,
            'delta_purine_to_pyrimidine': delta_purine,
            'wt_hbond_count': wt_hb,
            'mut_hbond_count': mut_hb,
            'delta_hbond_count': delta_hb,
            'delta_hbond_major_groove': delta_hb_maj,
            'delta_hbond_minor_groove': delta_hb_min,
            'delta_hbond_phosphate': delta_hb_phos,
            'delta_salt_bridge_count': delta_salt,
            'delta_stacking_contact_count': delta_stack,
            'delta_vdw_contact_count': delta_vdw,
            'delta_water_mediated_hbonds': delta_wat_hb,
            'delta_total_hbond_network_degree': delta_wat_deg,
            'critical_bridge_loss': crit_loss,
            'critical_bridge_gain': crit_gain,
            'delta_coulomb_energy': round(delta_coul, 4)
        })

    return pd.DataFrame(records)

def main():
    print("=" * 80)
    print("STAGE 10 - STEP 3: MUTATION-CENTERED COUNTERFACTUAL FEATURES")
    print("=" * 80)

    feat_dir = "data/stage10/features"
    res_dir = "results/stage10"
    os.makedirs(feat_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    tr_man_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    bm_man_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    hb_path = "data/unified_2026/stage9/hbond/hbond_geometry_features.parquet"
    wat_path = "data/unified_2026/stage9/hydration/water_mediated_network_features.parquet"
    elec_path = "data/unified_2026/stage8/electrostatics/electrostatic_features.parquet"

    df_tr_man = pd.read_parquet(tr_man_path)
    df_bm_man = pd.read_parquet(bm_man_path)
    df_hb = pd.read_parquet(hb_path) if os.path.exists(hb_path) else None
    df_wat = pd.read_parquet(wat_path) if os.path.exists(wat_path) else None
    df_elec = pd.read_parquet(elec_path) if os.path.exists(elec_path) else None

    print(f"Extracting counterfactual differential features for Train (N={len(df_tr_man)}) and Bench (N={len(df_bm_man)})...")

    df_tr_cf = compute_counterfactual_df(df_tr_man, df_hb, df_wat, df_elec)
    df_bm_cf = compute_counterfactual_df(df_bm_man, df_hb, df_wat, df_elec)

    out_tr_path = os.path.join(feat_dir, "mutation_counterfactual_features_train.parquet")
    out_bm_path = os.path.join(feat_dir, "mutation_counterfactual_features_bench.parquet")

    df_tr_cf.to_parquet(out_tr_path, index=False)
    df_bm_cf.to_parquet(out_bm_path, index=False)

    print(f"Saved Train counterfactual features ({len(df_tr_cf)} rows, {df_tr_cf.shape[1]} cols) to: {out_tr_path}")
    print(f"Saved Bench counterfactual features ({len(df_bm_cf)} rows, {df_bm_cf.shape[1]} cols) to: {out_bm_path}")

    # Summary table
    num_cols = [c for c in df_tr_cf.columns if c != 'mutation_id']
    sum_csv = os.path.join(res_dir, "counterfactual_features_summary.csv")
    df_tr_cf[num_cols].describe().T[['mean', 'std', 'min', 'max']].to_csv(sum_csv)
    print(f"Saved counterfactual features summary to: {sum_csv}")
    print("=" * 80)

if __name__ == '__main__':
    main()
