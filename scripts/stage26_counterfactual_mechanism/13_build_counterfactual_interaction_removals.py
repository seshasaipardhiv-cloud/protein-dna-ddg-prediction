"""
Stage 26 - Step 13: Build Counterfactual Interaction Removals
=============================================================
For each of the six physical mechanism specialists:
  [elec, hbond, pack, stack, solv, conf]
constructs counterfactual interaction removal states where the corresponding
interaction field is ablated (zeroed out).
This allows evaluating the model intervention attribution:
  C_k = y_hat(full) - y_hat(without k)
"""

import os
import numpy as np

def build_counterfactual_removals():
    print("=" * 80)
    print("STAGE 26 - STEP 13: BUILD COUNTERFACTUAL INTERACTION REMOVALS")
    print("=" * 80)

    # Load all 6 specialist fields
    f_elec = np.load("data/stage26/field_electrostatic.npz")
    f_hbond = np.load("data/stage26/field_hbond.npz")
    f_pack = np.load("data/stage26/field_packing.npz")
    f_stack = np.load("data/stage26/field_stacking.npz")
    f_solv = np.load("data/stage26/field_solvation.npz")
    f_conf = np.load("data/stage26/field_conformation.npz")

    specs = ["elec", "hbond", "pack", "stack", "solv", "conf"]
    fields_train = {
        "elec": f_elec['f_train'],
        "hbond": f_hbond['f_train'],
        "pack": f_pack['f_train'],
        "stack": f_stack['f_train'],
        "solv": f_solv['f_train'],
        "conf": f_conf['f_train']
    }
    fields_bench = {
        "elec": f_elec['f_bench'],
        "hbond": f_hbond['f_bench'],
        "pack": f_pack['f_bench'],
        "stack": f_stack['f_bench'],
        "solv": f_solv['f_bench'],
        "conf": f_conf['f_bench']
    }

    # Create ablated versions for each specialist
    out_dict = {}
    for spec in specs:
        # Train ablation: field for 'spec' is zeroed
        out_dict[f"rem_train_{spec}"] = np.zeros_like(fields_train[spec])
        out_dict[f"rem_bench_{spec}"] = np.zeros_like(fields_bench[spec])

    out_file = "data/stage26/counterfactual_removals.npz"
    np.savez_compressed(out_file, **out_dict)

    print(f"Saved counterfactual interaction removals to {out_file}:")
    print(f"  Generated removal masks for all 6 specialists across train (N=850) and bench (N=976).")
    print("Step 13 complete.")
    print("=" * 80)

if __name__ == '__main__':
    build_counterfactual_removals()
