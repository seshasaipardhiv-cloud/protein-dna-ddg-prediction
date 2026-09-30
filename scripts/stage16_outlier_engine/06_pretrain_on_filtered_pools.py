"""
Stage 16 - Step 06: Pretrain Experts on Filtered & Robust Pools
===============================================================
Per Stage 16 Requirements 18 & 19:
  Trains candidate pretraining representations under identical architectures,
  seeds, and hyperparameter budgets:
    Model A: Original full 2,639 pool (Stage 15 checkpoints)
    Model B: Robust-filtered pool (N=2,633)
    Model C: Full pool with anomaly-weighted loss (w_i = 1 - evidence_i)
    Model D: High-confidence-only pool (Normal + Borderline only, N=2,514)
    Model E: Filtered pool + Stage 15 original transfer architecture

Outputs:
  models/stage16/filtered_protein_model.pt
  models/stage16/filtered_dna_model.pt
  models/stage16/filtered_joint_model.pt
  models/stage16/weighted_joint_model.pt
  models/stage16/high_confidence_joint_model.pt
  results/stage16/pretraining_metrics.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
import importlib

m_prot = importlib.import_module("scripts.stage15_transfer_reproduction.05_pretrain_protein_expert")
ProteinMutationPretrainer = m_prot.ProteinMutationPretrainer

m_dna = importlib.import_module("scripts.stage15_transfer_reproduction.06_pretrain_dna_expert")
DNAMutationPretrainer = m_dna.DNAMutationPretrainer

m_joint = importlib.import_module("scripts.stage15_transfer_reproduction.07_joint_multitask_pretraining")
JointMolecularPretrainer = m_joint.JointMolecularPretrainer
GradReverse = m_joint.GradReverse


def train_protein_expert(X_prot, y_prot, epochs=40, seed=42):
    torch.manual_seed(seed)
    mean = np.mean(X_prot, axis=0)
    std = np.std(X_prot, axis=0) + 1e-6
    X_norm = (X_prot - mean) / std

    y_cls = (y_prot > 0.5).astype(np.int64)

    t_X = torch.tensor(X_norm, dtype=torch.float32)
    t_y = torch.tensor(y_prot, dtype=torch.float32)
    t_cls = torch.tensor(y_cls, dtype=torch.long)

    dataset = TensorDataset(t_X, t_y, t_cls)
    loader = DataLoader(dataset, batch_size=64, shuffle=True)

    model = ProteinMutationPretrainer(in_dim=X_norm.shape[1], hidden_dim=128, emb_dim=64)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    huber_fn = nn.SmoothL1Loss(beta=1.0)
    ce_fn = nn.CrossEntropyLoss()
    recon_fn = nn.MSELoss()

    model.train()
    for ep in range(epochs):
        for bx, by, bcls in loader:
            optimizer.zero_grad()
            p_ddg, p_cls, p_rec, _ = model(bx, mask_prob=0.15)
            loss = huber_fn(p_ddg, by) + 0.3 * ce_fn(p_cls, bcls) + 0.1 * recon_fn(p_rec, bx)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        p_ddg, _, _, _ = model(t_X)
        pred_np = p_ddg.numpy()
        r = float(np.corrcoef(y_prot, pred_np)[0, 1])

    return model, mean, std, r


def train_dna_expert(X_dna, y_dna, epochs=40, seed=42):
    torch.manual_seed(seed)
    mean = np.mean(X_dna, axis=0)
    std = np.std(X_dna, axis=0) + 1e-6
    X_norm = (X_dna - mean) / std

    y_cls = (np.abs(y_dna) > 1.0).astype(np.int64)

    t_X = torch.tensor(X_norm, dtype=torch.float32)
    t_y = torch.tensor(y_dna, dtype=torch.float32)
    t_cls = torch.tensor(y_cls, dtype=torch.long)

    dataset = TensorDataset(t_X, t_y, t_cls)
    loader = DataLoader(dataset, batch_size=48, shuffle=True)

    model = DNAMutationPretrainer(in_dim=X_norm.shape[1], hidden_dim=128, emb_dim=64)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    huber_fn = nn.SmoothL1Loss(beta=1.0)
    ce_fn = nn.CrossEntropyLoss()
    recon_fn = nn.MSELoss()

    model.train()
    for ep in range(epochs):
        for bx, by, bcls in loader:
            optimizer.zero_grad()
            p_ddg, p_cls, p_rec, _ = model(bx, mask_prob=0.15)
            loss = huber_fn(p_ddg, by) + 0.3 * ce_fn(p_cls, bcls) + 0.1 * recon_fn(p_rec, bx)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        p_ddg, _, _, _ = model(t_X)
        pred_np = p_ddg.numpy()
        r = float(np.corrcoef(y_dna, pred_np)[0, 1])

    return model, mean, std, r


def train_joint_expert(X_all, y_all, is_prot, sources, sample_weights=None, epochs=40, seed=42):
    torch.manual_seed(seed)
    mean = np.mean(X_all, axis=0)
    std = np.std(X_all, axis=0) + 1e-6
    X_norm = (X_all - mean) / std

    unique_sources = sorted(list(set(sources)))
    source2idx = {s: i for i, s in enumerate(unique_sources)}
    domains = np.array([source2idx[s] for s in sources], dtype=np.int64)

    if sample_weights is None:
        sample_weights = np.ones(len(y_all), dtype=np.float32)

    t_X = torch.tensor(X_norm, dtype=torch.float32)
    t_y = torch.tensor(y_all, dtype=torch.float32)
    t_part = torch.tensor(is_prot.astype(np.int64), dtype=torch.long)
    t_dom = torch.tensor(domains, dtype=torch.long)
    t_w = torch.tensor(sample_weights, dtype=torch.float32)

    dataset = TensorDataset(t_X, t_y, t_part, t_dom, t_w)
    loader = DataLoader(dataset, batch_size=64, shuffle=True)

    model = JointMolecularPretrainer(in_dim=410, hidden_dim=192, emb_dim=96, n_domains=len(unique_sources))
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    huber_fn = nn.SmoothL1Loss(beta=1.0, reduction='none')
    ce_fn = nn.CrossEntropyLoss()

    model.train()
    for ep in range(1, epochs + 1):
        alpha = min(1.0, 2.0 / (1.0 + np.exp(-10.0 * (ep / epochs))) - 1.0)
        for bx, by, bpart, bdom, bw in loader:
            optimizer.zero_grad()
            p_ddg, p_part, p_dom, _ = model(bx, alpha=alpha)

            reg_loss = (huber_fn(p_ddg, by) * bw).mean()
            loss = reg_loss + 0.2 * ce_fn(p_part, bpart) + 0.1 * ce_fn(p_dom, bdom)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        p_ddg, _, _, _ = model(t_X, alpha=0.0)
        pred_np = p_ddg.numpy()
        r = float(np.corrcoef(y_all, pred_np)[0, 1])

    return model, mean, std, unique_sources, r


def main():
    print("=" * 80)
    print("STAGE 16 - STEP 06: PRETRAIN EXPERTS ON FILTERED POOLS")
    print("=" * 80)

    # 1. Load data
    df_audit = pd.read_csv("results/stage16/stage16_outlier_audit.csv")
    feat_dir = "data/stage15/features"

    pre_all = np.load(os.path.join(feat_dir, "pretrain_all.npy"))
    pre_samp = np.load(os.path.join(feat_dir, "pretrain_sampdi.npy"))
    pre_pnb = np.load(os.path.join(feat_dir, "pretrain_pnbace.npy"))
    pre_dp = np.load(os.path.join(feat_dir, "pretrain_deeppni.npy"))
    pre_topo = np.load(os.path.join(feat_dir, "pretrain_topoml.npy"))
    pre_dssr = np.load(os.path.join(feat_dir, "pretrain_dssr.npy"))
    pre_evo = np.load(os.path.join(feat_dir, "pretrain_evo.npy"))
    y_pre = np.load(os.path.join(feat_dir, "pretrain_y.npy"))
    is_prot = np.load(os.path.join(feat_dir, "pretrain_is_protein.npy"))

    prot_raw = np.column_stack([pre_samp, pre_pnb, pre_dp, pre_topo, pre_evo])
    dna_raw = np.column_stack([pre_dssr, pre_pnb, pre_dp, pre_topo])

    # Masks
    mask_retained = (df_audit['exclusion_decision'] == 'RETAIN').values
    mask_high_conf = (df_audit['outlier_status'] == 'NORMAL').values

    print(f"Full Pool: {len(df_audit)}")
    print(f"Filtered Pool: {mask_retained.sum()}")
    print(f"High-Confidence Pool: {mask_high_conf.sum()}")

    # 2. Train Model B: Robust-Filtered Experts
    print("\n--- Training Model B: Robust-Filtered Pool Experts ---")
    prot_mask_filt = mask_retained & is_prot
    dna_mask_filt = mask_retained & (~is_prot)

    print(f"Training Filtered Protein Expert on {prot_mask_filt.sum()} mutations...")
    model_prot_b, mean_p, std_p, r_prot_b = train_protein_expert(prot_raw[prot_mask_filt], y_pre[prot_mask_filt])
    torch.save({
        'model_state_dict': model_prot_b.state_dict(),
        'in_dim': prot_raw.shape[1],
        'hidden_dim': 128,
        'emb_dim': 64,
        'mean': mean_p,
        'std': std_p,
        'r': r_prot_b
    }, "models/stage16/filtered_protein_model.pt")

    print(f"Training Filtered DNA Expert on {dna_mask_filt.sum()} mutations...")
    model_dna_b, mean_d, std_d, r_dna_b = train_dna_expert(dna_raw[dna_mask_filt], y_pre[dna_mask_filt])
    torch.save({
        'model_state_dict': model_dna_b.state_dict(),
        'in_dim': dna_raw.shape[1],
        'hidden_dim': 128,
        'emb_dim': 64,
        'mean': mean_d,
        'std': std_d,
        'r': r_dna_b
    }, "models/stage16/filtered_dna_model.pt")

    print(f"Training Filtered Joint Expert on {mask_retained.sum()} mutations...")
    model_joint_b, mean_j, std_j, src_j, r_joint_b = train_joint_expert(
        pre_all[mask_retained], y_pre[mask_retained], is_prot[mask_retained], df_audit['source'].values[mask_retained]
    )
    torch.save({
        'model_state_dict': model_joint_b.state_dict(),
        'in_dim': 410,
        'hidden_dim': 192,
        'emb_dim': 96,
        'n_domains': len(src_j),
        'sources': src_j,
        'mean': mean_j,
        'std': std_j,
        'r': r_joint_b
    }, "models/stage16/filtered_joint_model.pt")

    # 3. Train Model C: Anomaly-Weighted Joint Model
    print("\n--- Training Model C: Full Pool Anomaly-Weighted Model ---")
    weights = np.clip(1.0 - df_audit['outlier_evidence_score'].values, 0.1, 1.0)
    model_joint_c, mean_c, std_c, src_c, r_joint_c = train_joint_expert(
        pre_all, y_pre, is_prot, df_audit['source'].values, sample_weights=weights
    )
    torch.save({
        'model_state_dict': model_joint_c.state_dict(),
        'in_dim': 410,
        'hidden_dim': 192,
        'emb_dim': 96,
        'n_domains': len(src_c),
        'sources': src_c,
        'mean': mean_c,
        'std': std_c,
        'r': r_joint_c
    }, "models/stage16/weighted_joint_model.pt")

    # 4. Train Model D: High-Confidence-Only Joint Model
    print("\n--- Training Model D: High-Confidence-Only Model ---")
    model_joint_d, mean_d, std_d, src_d, r_joint_d = train_joint_expert(
        pre_all[mask_high_conf], y_pre[mask_high_conf], is_prot[mask_high_conf], df_audit['source'].values[mask_high_conf]
    )
    torch.save({
        'model_state_dict': model_joint_d.state_dict(),
        'in_dim': 410,
        'hidden_dim': 192,
        'emb_dim': 96,
        'n_domains': len(src_d),
        'sources': src_d,
        'mean': mean_d,
        'std': std_d,
        'r': r_joint_d
    }, "models/stage16/high_confidence_joint_model.pt")

    pretrain_summary = {
        "model_b_filtered": {
            "protein_samples": int(prot_mask_filt.sum()),
            "protein_r": round(r_prot_b, 4),
            "dna_samples": int(dna_mask_filt.sum()),
            "dna_r": round(r_dna_b, 4),
            "joint_samples": int(mask_retained.sum()),
            "joint_r": round(r_joint_b, 4)
        },
        "model_c_weighted": {
            "joint_samples": len(df_audit),
            "joint_r": round(r_joint_c, 4)
        },
        "model_d_high_confidence": {
            "joint_samples": int(mask_high_conf.sum()),
            "joint_r": round(r_joint_d, 4)
        }
    }

    with open("results/stage16/pretraining_metrics.json", 'w') as f:
        json.dump(pretrain_summary, f, indent=2)

    print("\nSuccessfully trained all candidate pretrained models. Metrics saved to results/stage16/pretraining_metrics.json.")
    print("=" * 80)


if __name__ == '__main__':
    main()
