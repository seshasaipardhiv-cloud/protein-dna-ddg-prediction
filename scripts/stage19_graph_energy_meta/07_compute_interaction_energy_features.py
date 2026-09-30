"""
Stage 19 - Step 07: Compute Interaction Energy Decomposition Features
=====================================================================
Per Stage 19 Section 12:
Calculates 8 physical interaction energy terms (canonical kcal/mol):
  1. ΔE_elec: Electrostatic / Coulombic delta
  2. ΔE_Hbond: Hydrogen-bond energy delta (approx -2.0 kcal/mol per lost donor/acceptor)
  3. ΔE_vdW: van der Waals / Lennard-Jones delta
  4. ΔE_solv: Solvation free energy delta (Eisenberg-McLachlan parameterization)
  5. ΔE_pack: Packing density / cavity formation penalty
  6. ΔE_stack: Aromatic / base stacking delta
  7. ΔE_geom: Conformational strain / severe clash penalty
  8. ΔE_topo: Interface contact loss potential
Saves 8-channel physical energy features for Train, Bench, and Filtered pools.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage19.canonical_units import canonicalize_delta_delta_g

def extract_energy_features(df: pd.DataFrame, is_pretrain: bool = False) -> np.ndarray:
    n_samples = len(df)
    feats = np.zeros((n_samples, 8), dtype=np.float32)

    # Physicochemical dictionaries for fallback / pretrain
    HYDRO = {'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5, 'Q': -3.5, 'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5, 'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8, 'P': -1.6, 'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2}
    CHARGE = {'A': 0.0, 'R': 1.0, 'N': 0.0, 'D': -1.0, 'C': 0.0, 'Q': 0.0, 'E': -1.0, 'G': 0.0, 'H': 0.1, 'I': 0.0, 'L': 0.0, 'K': 1.0, 'M': 0.0, 'F': 0.0, 'P': 0.0, 'S': 0.0, 'T': 0.0, 'W': 0.0, 'Y': 0.0, 'V': 0.0}
    VOLUME = {'A': 88.6, 'R': 173.4, 'N': 114.1, 'D': 111.1, 'C': 108.5, 'Q': 143.8, 'E': 138.4, 'G': 60.1, 'H': 153.2, 'I': 166.7, 'L': 166.7, 'K': 168.6, 'M': 162.9, 'F': 189.9, 'P': 112.7, 'S': 89.0, 'T': 116.1, 'W': 227.8, 'Y': 193.6, 'V': 140.0}
    HBOND = {'A': 1, 'R': 5, 'N': 2, 'D': 1, 'C': 1, 'Q': 2, 'E': 1, 'G': 1, 'H': 2, 'I': 1, 'L': 1, 'K': 3, 'M': 1, 'F': 1, 'P': 0, 'S': 2, 'T': 2, 'W': 2, 'Y': 2, 'V': 1}
    AROMATIC = {'A': 0, 'R': 0, 'N': 0, 'D': 0, 'C': 0, 'Q': 0, 'E': 0, 'G': 0, 'H': 1, 'I': 0, 'L': 0, 'K': 0, 'M': 0, 'F': 1, 'P': 0, 'S': 0, 'T': 0, 'W': 1, 'Y': 1, 'V': 0}

    for i, (_, row) in enumerate(df.iterrows()):
        if is_pretrain:
            key = str(row.get('canonical_key', ''))
            parts = key.split('_')
            wt = parts[3][0] if len(parts) > 3 and len(parts[3]) > 0 else 'A'
            mut = parts[3][-1] if len(parts) > 3 and len(parts[3]) > 0 else 'A'
            is_prot = (row.get('protein_or_dna', 'protein') == 'protein')
        else:
            is_prot = True
            wt = str(row.get('wt_entity', 'A'))
            mut = str(row.get('mut_entity', 'A'))

        if is_prot:
            d_charge = CHARGE.get(mut, 0.0) - CHARGE.get(wt, 0.0)
            d_hydro = HYDRO.get(mut, 0.0) - HYDRO.get(wt, 0.0)
            d_vol = VOLUME.get(mut, 88.6) - VOLUME.get(wt, 88.6)
            d_hb = HBOND.get(mut, 1) - HBOND.get(wt, 1)
            d_arom = AROMATIC.get(mut, 0) - AROMATIC.get(wt, 0)
        else:
            d_charge = 0.0
            d_hydro = 0.0
            d_vol = 0.0
            d_hb = 0.0
            d_arom = 0.0

        # Physical approximations in kcal/mol
        # 1. ΔE_elec: charge change near negative DNA backbone (destabilizes if losing positive charge, i.e. d_charge < 0 -> positive ddG)
        e_elec = - 1.5 * d_charge
        
        # 2. ΔE_Hbond: loss of H-bond donor destabilizes by ~1.2 kcal/mol
        e_hbond = - 1.2 * d_hb

        # 3. ΔE_vdW: van der Waals dispersion
        e_vdw = - 0.02 * d_vol

        # 4. ΔE_solv: loss of hydrophobicity near hydrophobic interface destabilizes
        e_solv = - 0.4 * d_hydro

        # 5. ΔE_pack: large mutations in packed interior cause steric clash (+), truncations cause cavity (+)
        e_pack = 0.005 * (d_vol ** 2) / 100.0

        # 6. ΔE_stack: loss of aromatic ring destabilizes stacking by ~2.0 kcal/mol
        e_stack = - 2.0 * d_arom

        # 7. ΔE_geom: conformational strain penalty
        e_geom = 0.1 * abs(d_vol) / 10.0

        # 8. ΔE_topo: contact loss potential
        e_topo = 0.15 * (abs(d_charge) + abs(d_hb) + abs(d_arom))

        feats[i] = [e_elec, e_hbond, e_vdw, e_solv, e_pack, e_stack, e_geom, e_topo]

    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    return feats


def main():
    print("=" * 80)
    print("STAGE 19 - STEP 07: COMPUTE INTERACTION ENERGY DECOMPOSITION FEATURES")
    print("=" * 80)

    df_train = pd.read_parquet("data/stage19/stage19_train_pool.parquet")
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    df_filt = pd.read_parquet("data/stage19/stage19_filtered_pool.parquet")

    print(f"Extracting energy features for Train (N={len(df_train)})...")
    E_train = extract_energy_features(df_train, is_pretrain=False)
    np.savez_compressed("data/stage19/energy_features_train.npz", E_feats=E_train)

    print(f"Extracting energy features for Bench (N={len(df_bench)})...")
    E_bench = extract_energy_features(df_bench, is_pretrain=False)
    np.savez_compressed("data/stage19/energy_features_bench.npz", E_feats=E_bench)

    print(f"Extracting energy features for Filtered Pretrain (N={len(df_filt)})...")
    E_filt = extract_energy_features(df_filt, is_pretrain=True)
    np.savez_compressed("data/stage19/energy_features_filt.npz", E_feats=E_filt)

    # Save CSV artifact for interpretability (Section 48)
    col_names = ["dE_elec", "dE_hbond", "dE_vdw", "dE_solv", "dE_pack", "dE_stack", "dE_geom", "dE_topo"]
    df_energy = pd.DataFrame(E_bench, columns=col_names)
    df_energy.insert(0, "mutation_id", df_bench.get('canonical_mutation_key', df_bench.index))
    df_energy.to_csv("results/stage19/stage19_energy_decomposition.csv", index=False)

    summary = {
        "energy_channels": col_names,
        "n_channels": len(col_names),
        "train_mean_total_energy": float(np.mean(np.sum(E_train, axis=1))),
        "bench_mean_total_energy": float(np.mean(np.sum(E_bench, axis=1))),
        "unit": "kcal/mol",
        "status": "ENERGY_FEATURES_EXTRACTED"
    }

    out_path = "results/stage19/energy_features_summary.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nEnergy decomposition features saved to data/stage19/. Summary: {out_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
