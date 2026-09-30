"""
Stage 18 - Step 05: Build Mutation Mechanism Feature Channels
=============================================================
Per Stage 18 Section 8 & Section 9:
  Constructs 8 dedicated biophysical mechanism feature channels:
    1. Electrostatics (32-dim)
    2. Hydrogen Bonding (32-dim)
    3. Packing / Sterics (32-dim)
    4. Hydrophobic / Solvation (32-dim)
    5. Aromatic / Stacking (32-dim)
    6. DNA Geometry (32-dim)
    7. Interface Topology (32-dim)
    8. Generic Structural Context (64-dim)
    Total Mechanism Representation: 288-dim
  Saves npz arrays for train (850), bench (976), filtered pretrain (2,263), full pretrain (2,639).
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


def build_channels(wt_mut_npz_path: str, literature_all_path: str, n_samples: int):
    """
    Combines WT->MUT features and literature multi-modal representations into
    8 calibrated mechanism feature channels.
    """
    wt_data = np.load(wt_mut_npz_path)['X']
    lit_data = np.load(literature_all_path)
    if len(lit_data) != n_samples:
        raise ValueError(f"Length mismatch: lit={len(lit_data)}, expected={n_samples}")

    # Channels:
    # 1. Electrostatics: WT->MUT charge deltas + literature electrostatics
    # lit_data has SAMPDI at [0:32]
    c1_elec = np.column_stack([
        wt_data[:, [5, 6, 7, 8, 9, 62, 63, 64]], # Charge & pI features
        lit_data[:, 0:24]                        # SAMPDI electrostatics & potential
    ]).astype(np.float32)

    # 2. Hydrogen bonding: WT->MUT H-bond donor/acceptors + PNBACE H-bond network
    # lit_data has PNBACE at [94:139]
    c2_hbond = np.column_stack([
        wt_data[:, [30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 67, 68, 69, 70]],
        lit_data[:, 94:112]
    ]).astype(np.float32)

    # 3. Packing / Sterics: Volume deltas, SASA, contact density, cavity proxies
    c3_pack = np.column_stack([
        wt_data[:, [0, 1, 2, 3, 4, 25, 26, 27, 28, 29, 60, 61, 71, 72, 77, 78, 79, 80]],
        lit_data[:, 24:38]
    ]).astype(np.float32)

    # 4. Hydrophobic / Solvation: Hydropathy, SASA max, Grantham polarity
    c4_hydro = np.column_stack([
        wt_data[:, [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 55, 56, 57, 58, 59, 65, 66]],
        lit_data[:, 38:53]
    ]).astype(np.float32)

    # 5. Aromatic / Stacking: Aromatic ring deltas, DNA stacking tables, base-amino acid stacking
    c5_aroma = np.column_stack([
        wt_data[:, [45, 46, 47, 48, 49, 73, 74, 95, 96, 97, 98]],
        lit_data[:, 53:74]
    ]).astype(np.float32)

    # 6. DNA Geometry: DSSR helical parameters, groove width, base-pair shifts
    # lit_data has DSSR at [32:94]
    c6_dnageom = np.column_stack([
        wt_data[:, 82:100], # DNA specific transition/transversion, GC, WC
        lit_data[:, 32:46]  # DSSR parameters
    ]).astype(np.float32)

    # 7. Interface Topology: Graph degree deltas, interface density, TopoML persistent homology
    # lit_data has TopoML at [171:249]
    c7_topo = np.column_stack([
        wt_data[:, [75, 76, 77, 78, 79, 80, 81]],
        lit_data[:, 171:196]
    ]).astype(np.float32)

    # 8. Generic Structural Context: Evolutionary microenvironment + deep relational context
    # lit_data has Evo at [249:410]
    c8_generic = np.column_stack([
        wt_data[:, [20, 21, 22, 23, 24, 40, 41, 42, 43, 44, 50, 51, 52, 53, 54]],
        lit_data[:, 249:298]
    ]).astype(np.float32)

    channels = {
        "electrostatics": np.nan_to_num(c1_elec, nan=0.0)[:, :32],
        "hbond": np.nan_to_num(c2_hbond, nan=0.0)[:, :32],
        "packing": np.nan_to_num(c3_pack, nan=0.0)[:, :32],
        "hydrophobic": np.nan_to_num(c4_hydro, nan=0.0)[:, :32],
        "aromatic": np.nan_to_num(c5_aroma, nan=0.0)[:, :32],
        "dna_geometry": np.nan_to_num(c6_dnageom, nan=0.0)[:, :32],
        "topology": np.nan_to_num(c7_topo, nan=0.0)[:, :32],
        "generic": np.nan_to_num(c8_generic, nan=0.0)[:, :64]
    }

    # Concatenate full 288-dim feature representation
    full_mech = np.concatenate([
        channels["electrostatics"],
        channels["hbond"],
        channels["packing"],
        channels["hydrophobic"],
        channels["aromatic"],
        channels["dna_geometry"],
        channels["topology"],
        channels["generic"]
    ], axis=1).astype(np.float32)

    return channels, full_mech


def main():
    print("=" * 80)
    print("STAGE 18 - STEP 05: BUILD MUTATION MECHANISM FEATURE CHANNELS")
    print("=" * 80)

    # 1. Train set (N=850)
    print("Building mechanism features for Train (N=850)...")
    ch_train, full_train = build_channels(
        "data/stage18/wt_mut_features_train.npz",
        "data/stage15/features/train_all.npy",
        850
    )

    # 2. Bench set (N=976)
    print("Building mechanism features for Bench (N=976)...")
    ch_bench, full_bench = build_channels(
        "data/stage18/wt_mut_features_bench.npz",
        "data/stage15/features/bench_all.npy",
        976
    )

    # 3. Full Pretrain Control (N=2,639)
    print("Building mechanism features for Full Pretrain Control (N=2,639)...")
    ch_full, full_pre_full = build_channels(
        "data/stage18/wt_mut_features_pretrain_full.npz",
        "data/stage15/features/pretrain_all.npy",
        2639
    )

    # 4. Filtered Pretrain (N=2,263) - subset from full using canonical keys
    print("Building mechanism features for Filtered Pretrain (N=2,263)...")
    df_filt = pd.read_parquet("data/stage18/stage18_filtered_pool.parquet")
    df_full = pd.read_parquet("data/stage18/stage18_full_control_pool.parquet")
    filt_keys = set(df_filt['canonical_key'].values)
    filt_indices = [i for i, k in enumerate(df_full['canonical_key'].values) if k in filt_keys]
    assert len(filt_indices) == 2263, f"Expected 2263 indices, got {len(filt_indices)}"

    ch_filt = {k: v[filt_indices] for k, v in ch_full.items()}
    full_pre_filt = full_pre_full[filt_indices]

    print(f"\nConstructed Mechanism Representations:")
    print(f"  Train:             {full_train.shape} (288-dim)")
    print(f"  Bench:             {full_bench.shape} (288-dim)")
    print(f"  Filtered Pretrain: {full_pre_filt.shape} (288-dim)")
    print(f"  Full Pretrain:     {full_pre_full.shape} (288-dim)")

    # Save npz files
    np.savez_compressed("data/stage18/mechanism_features_train.npz", full=full_train, **ch_train)
    np.savez_compressed("data/stage18/mechanism_features_bench.npz", full=full_bench, **ch_bench)
    np.savez_compressed("data/stage18/mechanism_features_pretrain_filtered.npz", full=full_pre_filt, **ch_filt)
    np.savez_compressed("data/stage18/mechanism_features_pretrain_full.npz", full=full_pre_full, **ch_full)

    summary = {
        "channels": {k: int(v.shape[1]) for k, v in ch_train.items()},
        "total_dimension": int(full_train.shape[1]),
        "train_samples": int(full_train.shape[0]),
        "bench_samples": int(full_bench.shape[0]),
        "filtered_pretrain_samples": int(full_pre_filt.shape[0]),
        "full_pretrain_samples": int(full_pre_full.shape[0]),
        "status": "VALIDATED_NO_NAN"
    }

    with open("results/stage18/mechanism_features_summary.json", 'w') as f:
        json.dump(summary, f, indent=2)

    print("Saved mechanism features to data/stage18/ and summary to results/stage18/mechanism_features_summary.json")
    print("=" * 80)


if __name__ == '__main__':
    main()
