"""
Stage 17 - Step 04: Transfer Filtered & Control Representations to 850 Training Set
==================================================================================
Per Stage 17 Requirements 5 & 6:
  Extracts multi-modal latent representations from pretrained checkpoints
  for:
    - 850 project training mutations
    - 976 frozen benchmark mutations (for final frozen inference only)

Embeddings extracted:
  - Protein Expert Embeddings (64-dim)
  - DNA Expert Embeddings (64-dim)
  - Joint Molecular Embeddings (96-dim)
  - Combined Transferred Representation (224-dim)

Outputs:
  data/stage17/transfer_embeddings_train.npz
  data/stage17/transfer_embeddings_bench.npz
  results/stage17/stage17_transfer_embeddings.parquet
"""

import os
import sys
import importlib
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

m_prot = importlib.import_module("scripts.stage15_transfer_reproduction.05_pretrain_protein_expert")
ProteinMutationPretrainer = m_prot.ProteinMutationPretrainer

m_dna = importlib.import_module("scripts.stage15_transfer_reproduction.06_pretrain_dna_expert")
DNAMutationPretrainer = m_dna.DNAMutationPretrainer

m_joint = importlib.import_module("scripts.stage15_transfer_reproduction.07_joint_multitask_pretraining")
JointMolecularPretrainer = m_joint.JointMolecularPretrainer


def extract_embeddings(model_dict, X_raw, is_joint=False):
    """Extracts normalized embeddings from pretrained checkpoints."""
    mean = model_dict['mean']
    std = model_dict['std']
    X_norm = (X_raw - mean) / std
    t_X = torch.tensor(X_norm, dtype=torch.float32)

    if is_joint:
        model = JointMolecularPretrainer(
            in_dim=model_dict['in_dim'],
            hidden_dim=model_dict['hidden_dim'],
            emb_dim=model_dict['emb_dim'],
            n_domains=model_dict['n_domains']
        )
        model.load_state_dict(model_dict['model_state_dict'])
        model.eval()
        with torch.no_grad():
            ddg_pred, _, _, emb = model(t_X, alpha=0.0)
    else:
        if model_dict['in_dim'] == 348:
            model = ProteinMutationPretrainer(
                in_dim=model_dict['in_dim'],
                hidden_dim=model_dict['hidden_dim'],
                emb_dim=model_dict['emb_dim']
            )
        else:
            model = DNAMutationPretrainer(
                in_dim=model_dict['in_dim'],
                hidden_dim=model_dict['hidden_dim'],
                emb_dim=model_dict['emb_dim']
            )
        model.load_state_dict(model_dict['model_state_dict'])
        model.eval()
        with torch.no_grad():
            ddg_pred, _, _, emb = model(t_X)

    return emb.numpy(), ddg_pred.numpy()


def main():
    print("=" * 80)
    print("STAGE 17 - STEP 04: TRANSFER REPRESENTATIONS TO 850 PROJECT TRAINING SET")
    print("=" * 80)

    feat_dir = "data/stage15/features"

    # 1. Load raw literature feature matrices
    tr_samp = np.load(os.path.join(feat_dir, "train_sampdi.npy"))
    bm_samp = np.load(os.path.join(feat_dir, "bench_sampdi.npy"))
    tr_dssr = np.load(os.path.join(feat_dir, "train_dssr.npy"))
    bm_dssr = np.load(os.path.join(feat_dir, "bench_dssr.npy"))
    tr_pnb = np.load(os.path.join(feat_dir, "train_pnbace.npy"))
    bm_pnb = np.load(os.path.join(feat_dir, "bench_pnbace.npy"))
    tr_dp = np.load(os.path.join(feat_dir, "train_deeppni.npy"))
    bm_dp = np.load(os.path.join(feat_dir, "bench_deeppni.npy"))
    tr_topo = np.load(os.path.join(feat_dir, "train_topoml.npy"))
    bm_topo = np.load(os.path.join(feat_dir, "bench_topoml.npy"))
    tr_evo = np.load(os.path.join(feat_dir, "train_evo.npy"))
    bm_evo = np.load(os.path.join(feat_dir, "bench_evo.npy"))
    tr_all = np.load(os.path.join(feat_dir, "train_all.npy"))
    bm_all = np.load(os.path.join(feat_dir, "bench_all.npy"))

    df_tr_manifest = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    df_bm_manifest = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")

    # Combine modality inputs
    tr_prot_raw = np.column_stack([tr_samp, tr_pnb, tr_dp, tr_topo, tr_evo])
    bm_prot_raw = np.column_stack([bm_samp, bm_pnb, bm_dp, bm_topo, bm_evo])

    tr_dna_raw = np.column_stack([tr_dssr, tr_pnb, tr_dp, tr_topo])
    bm_dna_raw = np.column_stack([bm_dssr, bm_pnb, bm_dp, bm_topo])

    # 2. Load Checkpoints (Filtered Primary Models)
    filt_prot_ckpt = torch.load("models/stage17/filtered_protein_model.pt", weights_only=False)
    filt_dna_ckpt = torch.load("models/stage17/filtered_dna_model.pt", weights_only=False)
    filt_joint_ckpt = torch.load("models/stage17/filtered_joint_model.pt", weights_only=False)

    # Load Checkpoints (Control Full Pool Models)
    ctrl_prot_ckpt = torch.load("models/stage17/control_protein_model.pt", weights_only=False)
    ctrl_dna_ckpt = torch.load("models/stage17/control_dna_model.pt", weights_only=False)
    ctrl_joint_ckpt = torch.load("models/stage17/control_joint_model.pt", weights_only=False)

    # 3. Extract Filtered Embeddings
    print("Extracting Filtered Primary Embeddings...")
    filt_emb_p_tr, filt_zs_p_tr = extract_embeddings(filt_prot_ckpt, tr_prot_raw)
    filt_emb_p_bm, filt_zs_p_bm = extract_embeddings(filt_prot_ckpt, bm_prot_raw)

    filt_emb_d_tr, filt_zs_d_tr = extract_embeddings(filt_dna_ckpt, tr_dna_raw)
    filt_emb_d_bm, filt_zs_d_bm = extract_embeddings(filt_dna_ckpt, bm_dna_raw)

    filt_emb_j_tr, filt_zs_j_tr = extract_embeddings(filt_joint_ckpt, tr_all, is_joint=True)
    filt_emb_j_bm, filt_zs_j_bm = extract_embeddings(filt_joint_ckpt, bm_all, is_joint=True)

    filt_comb_tr = np.column_stack([filt_emb_p_tr, filt_emb_d_tr, filt_emb_j_tr])
    filt_comb_bm = np.column_stack([filt_emb_p_bm, filt_emb_d_bm, filt_emb_j_bm])

    # 4. Extract Control Embeddings
    print("Extracting Control Full Pool Embeddings...")
    ctrl_emb_p_tr, ctrl_zs_p_tr = extract_embeddings(ctrl_prot_ckpt, tr_prot_raw)
    ctrl_emb_p_bm, ctrl_zs_p_bm = extract_embeddings(ctrl_prot_ckpt, bm_prot_raw)

    ctrl_emb_d_tr, ctrl_zs_d_tr = extract_embeddings(ctrl_dna_ckpt, tr_dna_raw)
    ctrl_emb_d_bm, ctrl_zs_d_bm = extract_embeddings(ctrl_dna_ckpt, bm_dna_raw)

    ctrl_emb_j_tr, ctrl_zs_j_tr = extract_embeddings(ctrl_joint_ckpt, tr_all, is_joint=True)
    ctrl_emb_j_bm, ctrl_zs_j_bm = extract_embeddings(ctrl_joint_ckpt, bm_all, is_joint=True)

    ctrl_comb_tr = np.column_stack([ctrl_emb_p_tr, ctrl_emb_d_tr, ctrl_emb_j_tr])
    ctrl_comb_bm = np.column_stack([ctrl_emb_p_bm, ctrl_emb_d_bm, ctrl_emb_j_bm])

    print(f"Extracted Filtered Embeddings Shape (Train):   {filt_comb_tr.shape}")
    print(f"Extracted Filtered Embeddings Shape (Bench):   {filt_comb_bm.shape}")
    print(f"Extracted Control Embeddings Shape (Train):    {ctrl_comb_tr.shape}")
    print(f"Extracted Control Embeddings Shape (Bench):    {ctrl_comb_bm.shape}")

    # 5. Save to NPZ archives
    np.savez_compressed(
        "data/stage17/transfer_embeddings_train.npz",
        filt_comb=filt_comb_tr,
        filt_prot=filt_emb_p_tr,
        filt_dna=filt_emb_d_tr,
        filt_joint=filt_emb_j_tr,
        ctrl_comb=ctrl_comb_tr,
        ctrl_prot=ctrl_emb_p_tr,
        ctrl_dna=ctrl_emb_d_tr,
        ctrl_joint=ctrl_emb_j_tr
    )

    np.savez_compressed(
        "data/stage17/transfer_embeddings_bench.npz",
        filt_comb=filt_comb_bm,
        filt_prot=filt_emb_p_bm,
        filt_dna=filt_emb_d_bm,
        filt_joint=filt_emb_j_bm,
        ctrl_comb=ctrl_comb_bm,
        ctrl_prot=ctrl_emb_p_bm,
        ctrl_dna=ctrl_emb_d_bm,
        ctrl_joint=ctrl_emb_j_bm
    )

    # 6. Save metadata dataframe for audit
    records_tr = []
    for i, mid in enumerate(df_tr_manifest['mutation_id']):
        records_tr.append({
            "mutation_id": mid,
            "split": "train",
            "filt_emb_norm": float(np.linalg.norm(filt_comb_tr[i])),
            "ctrl_emb_norm": float(np.linalg.norm(ctrl_comb_tr[i]))
        })
    for i, mid in enumerate(df_bm_manifest['mutation_id']):
        records_tr.append({
            "mutation_id": mid,
            "split": "bench",
            "filt_emb_norm": float(np.linalg.norm(filt_comb_bm[i])),
            "ctrl_emb_norm": float(np.linalg.norm(ctrl_comb_bm[i]))
        })

    df_meta = pd.DataFrame(records_tr)
    df_meta.to_parquet("results/stage17/stage17_transfer_embeddings.parquet", index=False)

    print("Saved transfer embeddings to data/stage17/ and results/stage17/stage17_transfer_embeddings.parquet.")
    print("=" * 80)


if __name__ == '__main__':
    main()
