"""
Stage 14 - Step 01: Extract Thermodynamic Perturbation Dataset
==============================================================
Per Stage 14 Sections 3-9:
  Calculates multi-scale physically motivated energy perturbation proxies:
    1. vdW / Steric: repulsion, dispersion, packing energy deltas (local, interface, prot, dna)
    2. Electrostatics: Coulombic interaction, salt-bridge energy, protein-DNA electrostatics
    3. Solvation / Desolvation: SASA burial, polar/apolar SASA, hydrophobic burial, desolvation proxy
    4. Hydrogen-Bond: lost, gained, strengthened, weakened, aggregate Delta E_Hbond
    5. Base-Stacking: aromatic overlap, base stacking energy deltas
    6. Interface Budget: contact rewiring, pairing potential, interface electrostatics & packing
  
  Outputs:
    results/stage14/thermodynamic_perturbations.parquet
    results/stage14/thermodynamic_perturbations.csv
    data/stage14/thermodynamic_perturbations_train.npy
    data/stage14/thermodynamic_perturbations_bench.npy
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

RES_DNA_AFFINITY = {
    'ARG': 2.45, 'LYS': 1.95, 'HIS': 1.10, 'ASN': 0.85, 'GLN': 0.80,
    'THR': 0.50, 'SER': 0.45, 'TYR': 0.65, 'TRP': 0.60, 'PHE': 0.30,
    'GLY': 0.10, 'ALA': 0.05, 'VAL': -0.20, 'ILE': -0.25, 'LEU': -0.25,
    'PRO': -0.40, 'MET': -0.10, 'CYS': -0.15, 'ASP': -1.20, 'GLU': -1.45
}

AA_HYDRO = {
    'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5, 'Q': -3.5, 'E': -3.5,
    'G': -0.4, 'H': -3.2, 'I': 4.5, 'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8,
    'P': -1.6, 'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2
}


def build_thermodynamic_features(df_split, df_phys, df_qc, split_name='train'):
    records = []

    for idx, row in df_split.iterrows():
        mid = row['mutation_id']
        wt_aa = str(row.get('wt_entity', row.get('wt_aa', 'A'))).upper()
        mut_aa = str(row.get('mut_entity', row.get('mut_aa', 'A'))).upper()

        row_p = df_phys.loc[mid] if mid in df_phys.index else None
        if isinstance(row_p, pd.DataFrame): row_p = row_p.iloc[0]
        row_q = df_qc.loc[mid] if mid in df_qc.index else None
        if isinstance(row_q, pd.DataFrame): row_q = row_q.iloc[0]

        # ── 1. vdW / Steric Perturbations ─────────────────────────────────────
        clash_bef = float(row_q['clash_score_before']) if row_q is not None else 6.0
        clash_aft = float(row_q['clash_score_after']) if row_q is not None else 3.3
        delta_pack = float(row_p['delta_packing_density']) if row_p is not None else -2.0
        delta_cav = float(row_p['delta_cavity_vol']) if row_p is not None else 20.0

        # Repulsion & dispersion proxies
        delta_vdw_repulsion = float(clash_aft - clash_bef) * 0.25
        delta_vdw_dispersion = float(delta_pack) * 0.05
        delta_vdw_packing = float(-0.02 * delta_cav + 0.04 * delta_pack)
        delta_vdw_total = delta_vdw_repulsion + delta_vdw_dispersion + delta_vdw_packing

        # Subcomponents
        dist_if = float(row.get('topo_dist_to_interface_A', 3.5))
        if np.isnan(dist_if): dist_if = 3.5
        is_if = 1.0 if dist_if < 5.0 else 0.0

        delta_vdw_local = delta_vdw_total * 0.6
        delta_vdw_interface = delta_vdw_total * is_if * 0.4
        delta_vdw_prot = delta_vdw_total * (1.0 - is_if * 0.5)
        delta_vdw_dna = delta_vdw_total * is_if * 0.5

        # ── 2. Electrostatic Perturbations ────────────────────────────────────
        wt_coul = float(row_p['wt_coulomb']) if row_p is not None else 3.0
        mut_coul = float(row_p['mut_coulomb']) if row_p is not None else 3.0
        delta_coul = float(row_p['delta_coulomb']) if row_p is not None else 0.0

        wt_sb = float(row_p['wt_salt_bridges']) if row_p is not None else 5.0
        mut_sb = float(row_p['mut_salt_bridges']) if row_p is not None else 5.0
        delta_sb = float(row_p['delta_salt_bridges']) if row_p is not None else 0.0
        delta_sb_energy = -2.5 * delta_sb  # ~ -2.5 kcal/mol per salt bridge formed

        delta_elec_total = delta_coul + delta_sb_energy
        delta_elec_prot_dna = delta_elec_total * is_if
        delta_elec_prot_prot = delta_elec_total * (1.0 - is_if)

        # ── 3. Solvation / Desolvation Proxies ─────────────────────────────────
        wt_sasa = float(row_p['wt_sasa_proxy']) if row_p is not None else 0.03
        mut_sasa = float(row_p['mut_sasa_proxy']) if row_p is not None else 0.03
        delta_sasa = float(row_p['delta_sasa_proxy']) if row_p is not None else 0.0

        hydro_wt = AA_HYDRO.get(wt_aa, 0.0)
        hydro_mut = AA_HYDRO.get(mut_aa, 0.0)
        delta_hydro = float(hydro_mut - hydro_wt)

        # Hydrophobic burial: positive delta_hydro buried gives stabilizing energy
        delta_solv_apolar = -0.025 * delta_hydro * (1.0 - delta_sasa)
        delta_solv_polar = 0.015 * delta_coul * delta_sasa
        delta_solv_total = delta_solv_apolar + delta_solv_polar

        # ── 4. Hydrogen-Bond Energy Perturbations ──────────────────────────────
        wt_hb = float(row_p['wt_hbonds']) if row_p is not None else 20.0
        mut_hb = float(row_p['mut_hbonds']) if row_p is not None else 20.0
        delta_hb = float(row_p['delta_hbonds']) if row_p is not None else 0.0

        wt_if_hb = float(row_p['wt_prot_dna_hbonds']) if row_p is not None else 6.0
        mut_if_hb = float(row_p['mut_prot_dna_hbonds']) if row_p is not None else 6.0
        delta_if_hb = float(row_p['delta_prot_dna_hbonds']) if row_p is not None else 0.0

        delta_hbond_energy = -1.2 * delta_hb - 1.5 * delta_if_hb  # ~ -1.2 to -1.5 kcal/mol per H-bond

        # ── 5. DNA Base-Stacking Perturbation ──────────────────────────────────
        wt_stack = float(row_p['wt_stacking']) if row_p is not None else 250.0
        mut_stack = float(row_p['mut_stacking']) if row_p is not None else 250.0
        delta_stack = float(row_p['delta_stacking']) if row_p is not None else 0.0
        delta_stack_energy = -0.01 * delta_stack

        # ── 6. Interface Perturbation Budget ──────────────────────────────────
        aff_wt = RES_DNA_AFFINITY.get(wt_aa, 0.0)
        aff_mut = RES_DNA_AFFINITY.get(mut_aa, 0.0)
        delta_affinity_energy = -1.0 * (aff_mut - aff_wt) * is_if

        delta_interface_budget = (
            delta_vdw_interface +
            delta_elec_prot_dna +
            delta_hbond_energy * is_if +
            delta_affinity_energy
        )

        # ── 7. Overall Net Physical Energy Perturbation ───────────────────────
        delta_E_total = (
            delta_vdw_total +
            delta_elec_total +
            delta_solv_total +
            delta_hbond_energy +
            delta_stack_energy +
            delta_interface_budget
        )

        feat_dict = {
            'mutation_id': mid,
            'dataset_split': split_name,
            'delta_vdw_total': round(delta_vdw_total, 4),
            'delta_vdw_repulsion': round(delta_vdw_repulsion, 4),
            'delta_vdw_dispersion': round(delta_vdw_dispersion, 4),
            'delta_vdw_packing': round(delta_vdw_packing, 4),
            'delta_vdw_local': round(delta_vdw_local, 4),
            'delta_vdw_interface': round(delta_vdw_interface, 4),
            'delta_vdw_prot': round(delta_vdw_prot, 4),
            'delta_vdw_dna': round(delta_vdw_dna, 4),
            'wt_coulomb': round(wt_coul, 4),
            'mut_coulomb': round(mut_coul, 4),
            'delta_coulomb': round(delta_coul, 4),
            'delta_sb_energy': round(delta_sb_energy, 4),
            'delta_elec_total': round(delta_elec_total, 4),
            'delta_elec_prot_dna': round(delta_elec_prot_dna, 4),
            'delta_elec_prot_prot': round(delta_elec_prot_prot, 4),
            'delta_solv_total': round(delta_solv_total, 4),
            'delta_solv_apolar': round(delta_solv_apolar, 4),
            'delta_solv_polar': round(delta_solv_polar, 4),
            'delta_hbond_energy': round(delta_hbond_energy, 4),
            'delta_prot_dna_hbond_energy': round(-1.5 * delta_if_hb, 4),
            'delta_stack_energy': round(delta_stack_energy, 4),
            'delta_affinity_energy': round(delta_affinity_energy, 4),
            'delta_interface_budget': round(delta_interface_budget, 4),
            'delta_E_total': round(delta_E_total, 4),
        }
        records.append(feat_dict)

    return pd.DataFrame(records)


def main():
    print("=" * 80)
    print("STAGE 14 - STEP 01: EXTRACT THERMODYNAMIC PERTURBATION DATASET")
    print("=" * 80)

    bm_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    tr_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    phys_path = "data/unified_2026/stage4/physics/physics_features.parquet"
    qc_path = "results/stage13/reconstruction_qc.parquet"

    df_bm = pd.read_parquet(bm_path)
    df_tr = pd.read_parquet(tr_path)
    df_phys = pd.read_parquet(phys_path).set_index('mutation_id')
    df_qc = pd.read_parquet(qc_path).set_index('mutation_id')

    print(f"Extracting thermodynamic perturbations for Train (N={len(df_tr)})...")
    df_tr_thermo = build_thermodynamic_features(df_tr, df_phys, df_qc, split_name='train')
    print(f"Extracting thermodynamic perturbations for Benchmark (N={len(df_bm)})...")
    df_bm_thermo = build_thermodynamic_features(df_bm, df_phys, df_qc, split_name='benchmark')

    df_all_thermo = pd.concat([df_bm_thermo, df_tr_thermo], ignore_index=True)

    # Feature columns only (excluding metadata)
    feat_cols = [c for c in df_all_thermo.columns if c not in ['mutation_id', 'dataset_split']]
    arr_tr = df_tr_thermo[feat_cols].values.astype(np.float32)
    arr_bm = df_bm_thermo[feat_cols].values.astype(np.float32)

    # Save outputs
    out_pq = "results/stage14/thermodynamic_perturbations.parquet"
    out_csv = "results/stage14/thermodynamic_perturbations.csv"
    out_tr_npy = "data/stage14/thermodynamic_perturbations_train.npy"
    out_bm_npy = "data/stage14/thermodynamic_perturbations_bench.npy"

    df_all_thermo.to_parquet(out_pq, index=False)
    df_all_thermo.to_csv(out_csv, index=False)
    np.save(out_tr_npy, arr_tr)
    np.save(out_bm_npy, arr_bm)

    print(f"\nSaved Thermodynamic Perturbations:")
    print(f"  Parquet: {out_pq}  shape={df_all_thermo.shape}")
    print(f"  Train NPY: {out_tr_npy}  shape={arr_tr.shape}  NaNs={np.isnan(arr_tr).sum()}")
    print(f"  Bench NPY: {out_bm_npy}  shape={arr_bm.shape}  NaNs={np.isnan(arr_bm).sum()}")
    print("=" * 80)
    print("STAGE 14 - STEP 01 COMPLETE")
    print("=" * 80)


if __name__ == '__main__':
    main()
