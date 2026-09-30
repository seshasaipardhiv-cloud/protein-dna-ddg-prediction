"""
Stage 26 - Step 15: Build Mechanism Signatures (Physics-Bottleneck Representation)
================================================================================
Passes the six physical specialist input fields through the PhysicsBottleneckEncoder
to construct:
  z_mechanism = [z_elec, z_hbond, z_pack, z_stack, z_solv, z_conf] (48 dim)
  plus 6 physical energy proxies [dE_elec, dE_hbond, dE_pack, dE_stack, dE_solv, dE_conf].
This serves as the central physics-bottleneck feature space.
"""

import os
import sys
import torch
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage26.mechanism_specialists import PhysicsBottleneckEncoder

def build_mechanism_signatures():
    print("=" * 80)
    print("STAGE 26 - STEP 15: BUILD MECHANISM SIGNATURES (PHYSICS-BOTTLENECK)")
    print("=" * 80)

    torch.manual_seed(42)
    np.random.seed(42)

    # 1. Load specialist fields
    f_elec = np.load("data/stage26/field_electrostatic.npz")
    f_hbond = np.load("data/stage26/field_hbond.npz")
    f_pack = np.load("data/stage26/field_packing.npz")
    f_stack = np.load("data/stage26/field_stacking.npz")
    f_solv = np.load("data/stage26/field_solvation.npz")
    f_conf = np.load("data/stage26/field_conformation.npz")

    # 2. Instantiate PhysicsBottleneckEncoder
    encoder = PhysicsBottleneckEncoder(
        dim_elec=6, dim_hbond=6, dim_pack=6, dim_stack=6, dim_solv=6, dim_conf=6, specialist_dim=8
    )
    encoder.eval()

    # 3. Forward pass for train
    with torch.no_grad():
        z_tr, energies_tr = encoder(
            torch.from_numpy(f_elec['f_train']),
            torch.from_numpy(f_hbond['f_train']),
            torch.from_numpy(f_pack['f_train']),
            torch.from_numpy(f_stack['f_train']),
            torch.from_numpy(f_solv['f_train']),
            torch.from_numpy(f_conf['f_train'])
        )
        z_mech_train = z_tr.numpy().astype(np.float32)
        dE_train = torch.cat([energies_tr[k] for k in ["dE_elec", "dE_hbond", "dE_pack", "dE_stack", "dE_solv", "dE_conf"]], dim=-1).numpy().astype(np.float32)

    # 4. Forward pass for bench
    with torch.no_grad():
        z_bn, energies_bn = encoder(
            torch.from_numpy(f_elec['f_bench']),
            torch.from_numpy(f_hbond['f_bench']),
            torch.from_numpy(f_pack['f_bench']),
            torch.from_numpy(f_stack['f_bench']),
            torch.from_numpy(f_solv['f_bench']),
            torch.from_numpy(f_conf['f_bench'])
        )
        z_mech_bench = z_bn.numpy().astype(np.float32)
        dE_bench = torch.cat([energies_bn[k] for k in ["dE_elec", "dE_hbond", "dE_pack", "dE_stack", "dE_solv", "dE_conf"]], dim=-1).numpy().astype(np.float32)

    out_file = "data/stage26/mechanism_signatures.npz"
    np.savez_compressed(
        out_file,
        z_mech_train=z_mech_train,
        z_mech_bench=z_mech_bench,
        dE_train=dE_train,
        dE_bench=dE_bench
    )

    # Save summary csv for inspection
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    df_sig = pd.DataFrame({
        "mutation_key": df_bench['canonical_mutation_key'],
        "pdb_id": df_bench['pdb_id'],
        "dE_elec": dE_bench[:, 0],
        "dE_hbond": dE_bench[:, 1],
        "dE_pack": dE_bench[:, 2],
        "dE_stack": dE_bench[:, 3],
        "dE_solv": dE_bench[:, 4],
        "dE_conf": dE_bench[:, 5],
        "z_norm": np.linalg.norm(z_mech_bench, axis=1)
    })
    os.makedirs("results/stage26", exist_ok=True)
    df_sig.to_csv("results/stage26/stage26_mechanism_signatures.csv", index=False)

    print(f"Saved mechanism signatures to {out_file}:")
    print(f"  Train: z_mech={z_mech_train.shape}, dE={dE_train.shape}")
    print(f"  Bench: z_mech={z_mech_bench.shape}, dE={dE_bench.shape}")
    print(f"  Exported inspection signatures to results/stage26/stage26_mechanism_signatures.csv")
    print("Step 15 complete.")
    print("=" * 80)

if __name__ == '__main__':
    build_mechanism_signatures()
