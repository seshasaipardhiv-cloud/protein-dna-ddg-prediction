"""
Stage 17 - Step 03: Pretrain Filtered Representations and Control Experts
=========================================================================
Per Stage 17 Requirements 4 & 5:
  Trains candidate representations on:
    1. Filtered Primary Pool (N=2,263 mutations)
       - Filtered Protein Expert (N=1,523, in_dim=348, hidden=128, emb=64)
       - Filtered DNA Expert (N=740, in_dim=217, hidden=128, emb=64)
       - Filtered Joint Multi-Task Expert (N=2,263, in_dim=410, hidden=192, emb=96)
    2. Control Full Pool (N=2,639 mutations)
       - Control Protein Expert (N=1,739)
       - Control DNA Expert (N=900)
       - Control Joint Expert (N=2,639)

Outputs:
  models/stage17/filtered_protein_model.pt
  models/stage17/filtered_dna_model.pt
  models/stage17/filtered_joint_model.pt
  models/stage17/control_protein_model.pt
  models/stage17/control_dna_model.pt
  models/stage17/control_joint_model.pt
  results/stage17/pretraining_metrics.json
"""

import os
import sys
import json
import importlib
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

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


def train_joint_expert(X_joint, y_joint, is_prot, sources, epochs=40, seed=42):
    torch.manual_seed(seed)
    mean = np.mean(X_joint, axis=0)
    std = np.std(X_joint, axis=0) + 1e-6
    X_norm = (X_joint - mean) / std

    uniq_sources = sorted(list(set(sources)))
    src_to_idx = {s: i for i, s in enumerate(uniq_sources)}
    src_idx = np.array([src_to_idx[s] for s in sources], dtype=np.int64)

    t_X = torch.tensor(X_norm, dtype=torch.float32)
    t_y = torch.tensor(y_joint, dtype=torch.float32)
    t_prot = torch.tensor(is_prot.astype(np.int64), dtype=torch.long)
    t_src = torch.tensor(src_idx, dtype=torch.long)

    dataset = TensorDataset(t_X, t_y, t_prot, t_src)
    loader = DataLoader(dataset, batch_size=64, shuffle=True)

    model = JointMolecularPretrainer(in_dim=X_norm.shape[1], hidden_dim=192, emb_dim=96, n_domains=len(uniq_sources))
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    huber_fn = nn.SmoothL1Loss(beta=1.0)
    ce_fn = nn.CrossEntropyLoss()
    recon_fn = nn.MSELoss()

    model.train()
    for ep in range(epochs):
        alpha_grl = 2.0 / (1.0 + np.exp(-10 * (ep / epochs))) - 1.0
        for bx, by, bprot, bsrc in loader:
            optimizer.zero_grad()
            p_ddg, p_prot, p_dom, _ = model(bx, alpha=alpha_grl)
            loss_ddg = huber_fn(p_ddg, by)
            loss_prot = ce_fn(p_prot, bprot)
            loss_dom = ce_fn(p_dom, bsrc)
            total_loss = loss_ddg + 0.3 * loss_prot + 0.1 * loss_dom
            total_loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        p_ddg, _, _, _ = model(t_X, alpha=0.0)
        pred_np = p_ddg.numpy()
        r = float(np.corrcoef(y_joint, pred_np)[0, 1])

    return model, mean, std, uniq_sources, r


def main():
    print("=" * 80)
    print("STAGE 17 - STEP 03: PRETRAIN FILTERED REPRESENTATIONS & CONTROL EXPERTS")
    print("=" * 80)

    filt_data = np.load("data/stage17/pretrain_filtered_features.npz", allow_pickle=True)
    ctrl_data = np.load("data/stage17/pretrain_control_features.npz", allow_pickle=True)

    out_models_dir = "models/stage17"
    os.makedirs(out_models_dir, exist_ok=True)

    # 1. Train Filtered Primary Experts
    print("\n--- Training Filtered Primary Experts (N=2,263) ---")
    print(f"Training Filtered Protein Expert on {len(filt_data['y_prot'])} mutations...")
    model_prot_f, mean_pf, std_pf, r_prot_f = train_protein_expert(filt_data['X_prot'], filt_data['y_prot'])
    torch.save({
        'model_state_dict': model_prot_f.state_dict(),
        'in_dim': filt_data['X_prot'].shape[1],
        'hidden_dim': 128,
        'emb_dim': 64,
        'mean': mean_pf,
        'std': std_pf,
        'r': r_prot_f
    }, os.path.join(out_models_dir, "filtered_protein_model.pt"))

    print(f"Training Filtered DNA Expert on {len(filt_data['y_dna'])} mutations...")
    model_dna_f, mean_df, std_df, r_dna_f = train_dna_expert(filt_data['X_dna'], filt_data['y_dna'])
    torch.save({
        'model_state_dict': model_dna_f.state_dict(),
        'in_dim': filt_data['X_dna'].shape[1],
        'hidden_dim': 128,
        'emb_dim': 64,
        'mean': mean_df,
        'std': std_df,
        'r': r_dna_f
    }, os.path.join(out_models_dir, "filtered_dna_model.pt"))

    print(f"Training Filtered Joint Expert on {len(filt_data['y_joint'])} mutations...")
    model_joint_f, mean_jf, std_jf, src_jf, r_joint_f = train_joint_expert(
        filt_data['X_joint'], filt_data['y_joint'], filt_data['is_prot'], filt_data['sources']
    )
    torch.save({
        'model_state_dict': model_joint_f.state_dict(),
        'in_dim': filt_data['X_joint'].shape[1],
        'hidden_dim': 192,
        'emb_dim': 96,
        'n_domains': len(src_jf),
        'sources': src_jf,
        'mean': mean_jf,
        'std': std_jf,
        'r': r_joint_f
    }, os.path.join(out_models_dir, "filtered_joint_model.pt"))

    # 2. Train Control Full Pool Experts
    print("\n--- Training Control Full Pool Experts (N=2,639) ---")
    print(f"Training Control Protein Expert on {len(ctrl_data['y_prot'])} mutations...")
    model_prot_c, mean_pc, std_pc, r_prot_c = train_protein_expert(ctrl_data['X_prot'], ctrl_data['y_prot'])
    torch.save({
        'model_state_dict': model_prot_c.state_dict(),
        'in_dim': ctrl_data['X_prot'].shape[1],
        'hidden_dim': 128,
        'emb_dim': 64,
        'mean': mean_pc,
        'std': std_pc,
        'r': r_prot_c
    }, os.path.join(out_models_dir, "control_protein_model.pt"))

    print(f"Training Control DNA Expert on {len(ctrl_data['y_dna'])} mutations...")
    model_dna_c, mean_dc, std_dc, r_dna_c = train_dna_expert(ctrl_data['X_dna'], ctrl_data['y_dna'])
    torch.save({
        'model_state_dict': model_dna_c.state_dict(),
        'in_dim': ctrl_data['X_dna'].shape[1],
        'hidden_dim': 128,
        'emb_dim': 64,
        'mean': mean_dc,
        'std': std_dc,
        'r': r_dna_c
    }, os.path.join(out_models_dir, "control_dna_model.pt"))

    print(f"Training Control Joint Expert on {len(ctrl_data['y_joint'])} mutations...")
    model_joint_c, mean_jc, std_jc, src_jc, r_joint_c = train_joint_expert(
        ctrl_data['X_joint'], ctrl_data['y_joint'], ctrl_data['is_prot'], ctrl_data['sources']
    )
    torch.save({
        'model_state_dict': model_joint_c.state_dict(),
        'in_dim': ctrl_data['X_joint'].shape[1],
        'hidden_dim': 192,
        'emb_dim': 96,
        'n_domains': len(src_jc),
        'sources': src_jc,
        'mean': mean_jc,
        'std': std_jc,
        'r': r_joint_c
    }, os.path.join(out_models_dir, "control_joint_model.pt"))

    # Summary JSON
    summary = {
        "filtered_experts": {
            "protein_samples": int(len(filt_data['y_prot'])),
            "protein_r": round(r_prot_f, 4),
            "dna_samples": int(len(filt_data['y_dna'])),
            "dna_r": round(r_dna_f, 4),
            "joint_samples": int(len(filt_data['y_joint'])),
            "joint_r": round(r_joint_f, 4)
        },
        "control_experts": {
            "protein_samples": int(len(ctrl_data['y_prot'])),
            "protein_r": round(r_prot_c, 4),
            "dna_samples": int(len(ctrl_data['y_dna'])),
            "dna_r": round(r_dna_c, 4),
            "joint_samples": int(len(ctrl_data['y_joint'])),
            "joint_r": round(r_joint_c, 4)
        }
    }

    metrics_path = "results/stage17/pretraining_metrics.json"
    with open(metrics_path, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved pretraining metrics to: {metrics_path}")
    print("=" * 80)


if __name__ == '__main__':
    main()
