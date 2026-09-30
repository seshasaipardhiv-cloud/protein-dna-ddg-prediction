"""
Stage 17 - Step 02: Prepare Filtered & Control Pretraining Feature Arrays
========================================================================
Per Stage 17 Requirements 3, 4, & 5:
  Extracts and organizes multi-modal pretraining feature arrays for:
    1. Filtered Primary Pool (N=2,263, Protein N=1,523, DNA N=740)
    2. Control Full Pool (N=2,639, Protein N=1,739, DNA N=900)
  Features combined:
    - Protein inputs (dim=348): SAMPDI (32) + PNBACE (45) + DeepPNI (32) + TopoML (78) + Evo (161)
    - DNA inputs (dim=217): DSSR (62) + PNBACE (45) + DeepPNI (32) + TopoML (78)
    - Joint inputs (dim=410): Full multi-modal feature vector
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


def main():
    print("=" * 80)
    print("STAGE 17 - STEP 02: PREPARE PRETRAINING FEATURE ARRAYS")
    print("=" * 80)

    feat_dir = "data/stage15/features"
    audit_path = "results/stage16/stage16_outlier_audit.csv"

    df_audit = pd.read_csv(audit_path)
    assert len(df_audit) == 2639, f"Expected 2639 mutations in audit table, got {len(df_audit)}"

    # Load Stage 15 multi-modal pretraining arrays
    pre_all = np.load(os.path.join(feat_dir, "pretrain_all.npy"))
    pre_samp = np.load(os.path.join(feat_dir, "pretrain_sampdi.npy"))
    pre_pnb = np.load(os.path.join(feat_dir, "pretrain_pnbace.npy"))
    pre_dp = np.load(os.path.join(feat_dir, "pretrain_deeppni.npy"))
    pre_topo = np.load(os.path.join(feat_dir, "pretrain_topoml.npy"))
    pre_dssr = np.load(os.path.join(feat_dir, "pretrain_dssr.npy"))
    pre_evo = np.load(os.path.join(feat_dir, "pretrain_evo.npy"))
    y_pre = np.load(os.path.join(feat_dir, "pretrain_y.npy"))
    is_prot = np.load(os.path.join(feat_dir, "pretrain_is_protein.npy"))

    # Assemble raw representations
    prot_raw = np.column_stack([pre_samp, pre_pnb, pre_dp, pre_topo, pre_evo])
    dna_raw = np.column_stack([pre_dssr, pre_pnb, pre_dp, pre_topo])

    assert prot_raw.shape == (2639, 348), f"Expected (2639, 348), got {prot_raw.shape}"
    assert dna_raw.shape == (2639, 217), f"Expected (2639, 217), got {dna_raw.shape}"
    assert pre_all.shape == (2639, 410), f"Expected (2639, 410), got {pre_all.shape}"

    # Filtered mask (strictly NORMAL core)
    mask_filt = (df_audit['outlier_status'] == 'NORMAL').values
    assert mask_filt.sum() == 2263, f"Expected 2263 filtered samples, got {mask_filt.sum()}"

    prot_mask_filt = mask_filt & is_prot
    dna_mask_filt = mask_filt & (~is_prot)

    prot_mask_ctrl = is_prot
    dna_mask_ctrl = ~is_prot

    print(f"Filtered Pool:  Total={mask_filt.sum()}, Protein={prot_mask_filt.sum()}, DNA={dna_mask_filt.sum()}")
    print(f"Control Pool:   Total={len(is_prot)}, Protein={prot_mask_ctrl.sum()}, DNA={dna_mask_ctrl.sum()}")

    # Save to data/stage17/
    out_dir = "data/stage17"
    os.makedirs(out_dir, exist_ok=True)

    np.savez_compressed(
        os.path.join(out_dir, "pretrain_filtered_features.npz"),
        mask_filt=mask_filt,
        prot_mask=prot_mask_filt,
        dna_mask=dna_mask_filt,
        X_joint=pre_all[mask_filt],
        y_joint=y_pre[mask_filt],
        is_prot=is_prot[mask_filt],
        sources=df_audit['source'].values[mask_filt],
        X_prot=prot_raw[prot_mask_filt],
        y_prot=y_pre[prot_mask_filt],
        X_dna=dna_raw[dna_mask_filt],
        y_dna=y_pre[dna_mask_filt]
    )

    np.savez_compressed(
        os.path.join(out_dir, "pretrain_control_features.npz"),
        prot_mask=prot_mask_ctrl,
        dna_mask=dna_mask_ctrl,
        X_joint=pre_all,
        y_joint=y_pre,
        is_prot=is_prot,
        sources=df_audit['source'].values,
        X_prot=prot_raw[prot_mask_ctrl],
        y_prot=y_pre[prot_mask_ctrl],
        X_dna=dna_raw[dna_mask_ctrl],
        y_dna=y_pre[dna_mask_ctrl]
    )

    print(f"Saved filtered pretraining features to: {os.path.join(out_dir, 'pretrain_filtered_features.npz')}")
    print(f"Saved control pretraining features to:  {os.path.join(out_dir, 'pretrain_control_features.npz')}")
    print("=" * 80)


if __name__ == '__main__':
    main()
