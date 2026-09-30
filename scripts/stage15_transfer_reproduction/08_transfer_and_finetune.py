"""
Stage 15 - Step 08: Cross-Dataset Transfer and Parameter-Efficient Fine-Tuning
==============================================================================
Per Stage 15 Requirements 8 & 9:
  Transfers frozen & adapted representations from the independent pretraining
  pool to the project training dataset (N=850) under strict 5-fold PDB GroupKFold.

  Transfer Architectures:
    1. ZeroShot_Literature: Direct zero-shot inference of pretrained expert heads
    2. LinearProbe_Ridge: L2-regularized linear probe on 224-dim transferred representations
    3. Huber_Robust_Probe: Robust linear probe on transferred representations
    4. PEFT_Bottleneck: Bottleneck residual adapter (224 -> 32 -> 1) trained per fold
    5. GBDT_Transferred: Gradient boosted trees on transferred embeddings + raw features

Outputs:
  results/stage15/transfer_cv_results.csv
  results/stage15/oof_transfer_predictions.parquet
  results/stage15/bench_transfer_predictions.parquet
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import RidgeCV, HuberRegressor
import lightgbm as lgb

import importlib
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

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
        model = JointMolecularPretrainer(in_dim=model_dict['in_dim'], hidden_dim=model_dict['hidden_dim'], emb_dim=model_dict['emb_dim'], n_domains=model_dict['n_domains'])
        model.load_state_dict(model_dict['model_state_dict'])
        model.eval()
        with torch.no_grad():
            ddg_pred, _, _, emb = model(t_X, alpha=0.0)
    else:
        # Either protein or dna
        if model_dict['in_dim'] == 348:
            model = ProteinMutationPretrainer(in_dim=model_dict['in_dim'], hidden_dim=model_dict['hidden_dim'], emb_dim=model_dict['emb_dim'])
        else:
            model = DNAMutationPretrainer(in_dim=model_dict['in_dim'], hidden_dim=model_dict['hidden_dim'], emb_dim=model_dict['emb_dim'])
        model.load_state_dict(model_dict['model_state_dict'])
        model.eval()
        with torch.no_grad():
            ddg_pred, _, _, emb = model(t_X)
            
    return emb.numpy(), ddg_pred.numpy()


class BottleneckAdapter(nn.Module):
    def __init__(self, in_dim=224, bottle_dim=32):
        super().__init__()
        self.down = nn.Linear(in_dim, bottle_dim)
        self.act = nn.SiLU()
        self.up = nn.Linear(bottle_dim, in_dim)
        self.norm = nn.LayerNorm(in_dim)
        self.head = nn.Linear(in_dim, 1)

    def forward(self, x):
        res = x
        h = self.act(self.down(x))
        h = self.up(h)
        h = self.norm(res + h)
        return self.head(h).squeeze(-1)


def train_peft_adapter(X_tr, y_tr, X_val, epochs=50, lr=1e-3):
    torch.manual_seed(42)
    model = BottleneckAdapter(in_dim=X_tr.shape[1], bottle_dim=32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    loss_fn = nn.SmoothL1Loss(beta=1.0)
    
    t_X_tr = torch.tensor(X_tr, dtype=torch.float32)
    t_y_tr = torch.tensor(y_tr, dtype=torch.float32)
    t_X_val = torch.tensor(X_val, dtype=torch.float32)
    
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        pred = model(t_X_tr)
        loss = loss_fn(pred, t_y_tr)
        loss.backward()
        optimizer.step()
        
    model.eval()
    with torch.no_grad():
        val_pred = model(t_X_val).numpy()
    return val_pred, model


def main():
    print("=" * 80)
    print("STAGE 15 - STEP 08: CROSS-DATASET TRANSFER AND PARAMETER-EFFICIENT FINE-TUNING")
    print("=" * 80)

    feat_dir = "data/stage15/features"
    os.makedirs("results/stage15", exist_ok=True)

    # 1. Load train and bench raw features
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

    y_tr = np.load(os.path.join(feat_dir, "train_y.npy"))
    y_bm = np.load(os.path.join(feat_dir, "bench_y.npy"))

    # Load manifests for folds and IDs
    df_tr_manifest = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    df_bm_manifest = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    folds = df_tr_manifest['fold'].values

    # Protein inputs: 32 + 45 + 32 + 78 + 161 = 348
    tr_prot_raw = np.column_stack([tr_samp, tr_pnb, tr_dp, tr_topo, tr_evo])
    bm_prot_raw = np.column_stack([bm_samp, bm_pnb, bm_dp, bm_topo, bm_evo])

    # DNA inputs: 62 + 45 + 32 + 78 = 217
    tr_dna_raw = np.column_stack([tr_dssr, tr_pnb, tr_dp, tr_topo])
    bm_dna_raw = np.column_stack([bm_dssr, bm_pnb, bm_dp, bm_topo])

    # 2. Extract pretrained embeddings & zero-shot predictions
    prot_ckpt = torch.load("models/stage15/protein_pretrained_model.pt", weights_only=False)
    dna_ckpt = torch.load("models/stage15/dna_pretrained_model.pt", weights_only=False)
    joint_ckpt = torch.load("models/stage15/joint_pretrained_model.pt", weights_only=False)

    emb_p_tr, zs_p_tr = extract_embeddings(prot_ckpt, tr_prot_raw)
    emb_p_bm, zs_p_bm = extract_embeddings(prot_ckpt, bm_prot_raw)

    emb_d_tr, zs_d_tr = extract_embeddings(dna_ckpt, tr_dna_raw)
    emb_d_bm, zs_d_bm = extract_embeddings(dna_ckpt, bm_dna_raw)

    emb_j_tr, zs_j_tr = extract_embeddings(joint_ckpt, tr_all, is_joint=True)
    emb_j_bm, zs_j_bm = extract_embeddings(joint_ckpt, bm_all, is_joint=True)

    # Combined representations: 64 + 64 + 96 = 224 dims
    rep_tr = np.column_stack([emb_p_tr, emb_d_tr, emb_j_tr])
    rep_bm = np.column_stack([emb_p_bm, emb_d_bm, emb_j_bm])

    # Representation + raw features for GBDT: 224 + 410 = 634 dims
    rep_raw_tr = np.column_stack([rep_tr, tr_all])
    rep_raw_bm = np.column_stack([rep_bm, bm_all])

    print(f"Transferred representation shapes: Train {rep_tr.shape}, Bench {rep_bm.shape}")

    # 3. Model 1: ZeroShot Literature
    # Average of zero-shot expert predictions
    zs_oof = (zs_p_tr + zs_d_tr + zs_j_tr) / 3.0
    zs_bench = (zs_p_bm + zs_d_bm + zs_j_bm) / 3.0
    m_zs = compute_metrics(y_tr, zs_oof)

    # 4. Model 2: LinearProbe_Ridge (5-fold CV)
    ridge_oof = np.zeros(len(y_tr), dtype=np.float64)
    ridge_bench_preds = []
    
    # Model 3: Huber_Robust_Probe
    huber_oof = np.zeros(len(y_tr), dtype=np.float64)
    huber_bench_preds = []

    # Model 4: PEFT_Bottleneck
    peft_oof = np.zeros(len(y_tr), dtype=np.float64)
    peft_bench_preds = []

    # Model 5: GBDT_Transferred
    gbdt_oof = np.zeros(len(y_tr), dtype=np.float64)
    gbdt_bench_preds = []

    print("Evaluating 5-fold PDB GroupKFold transfer and fine-tuning...")
    for f in range(5):
        val_mask = (folds == f)
        tr_mask = ~val_mask

        # Ridge
        ridge = RidgeCV(alphas=np.logspace(-2, 4, 30))
        ridge.fit(rep_tr[tr_mask], y_tr[tr_mask])
        ridge_oof[val_mask] = ridge.predict(rep_tr[val_mask])
        ridge_bench_preds.append(ridge.predict(rep_bm))

        # Huber
        huber = HuberRegressor(max_iter=500, alpha=1.0)
        huber.fit(rep_tr[tr_mask], y_tr[tr_mask])
        huber_oof[val_mask] = huber.predict(rep_tr[val_mask])
        huber_bench_preds.append(huber.predict(rep_bm))

        # PEFT
        v_pred, peft_mod = train_peft_adapter(rep_tr[tr_mask], y_tr[tr_mask], rep_tr[val_mask], epochs=40)
        peft_oof[val_mask] = v_pred
        with torch.no_grad():
            peft_bench_preds.append(peft_mod(torch.tensor(rep_bm, dtype=torch.float32)).numpy())

        # GBDT
        lgb_mod = lgb.LGBMRegressor(
            n_estimators=120,
            learning_rate=0.03,
            max_depth=4,
            colsample_bytree=0.7,
            subsample=0.85,
            random_state=42 + f,
            verbose=-1
        )
        lgb_mod.fit(rep_raw_tr[tr_mask], y_tr[tr_mask])
        gbdt_oof[val_mask] = lgb_mod.predict(rep_raw_tr[val_mask])
        gbdt_bench_preds.append(lgb_mod.predict(rep_raw_bm))

    ridge_bench = np.mean(ridge_bench_preds, axis=0)
    huber_bench = np.mean(huber_bench_preds, axis=0)
    peft_bench = np.mean(peft_bench_preds, axis=0)
    gbdt_bench = np.mean(gbdt_bench_preds, axis=0)

    # Compute CV metrics
    m_ridge = compute_metrics(y_tr, ridge_oof)
    m_huber = compute_metrics(y_tr, huber_oof)
    m_peft = compute_metrics(y_tr, peft_oof)
    m_gbdt = compute_metrics(y_tr, gbdt_oof)

    results = [
        {"model": "ZeroShot_Literature", "CV_r": m_zs['r'], "CV_R2": m_zs['R2'], "CV_MAE": m_zs['mae'], "CV_RMSE": m_zs['rmse']},
        {"model": "LinearProbe_Ridge", "CV_r": m_ridge['r'], "CV_R2": m_ridge['R2'], "CV_MAE": m_ridge['mae'], "CV_RMSE": m_ridge['rmse']},
        {"model": "Huber_Robust_Probe", "CV_r": m_huber['r'], "CV_R2": m_huber['R2'], "CV_MAE": m_huber['mae'], "CV_RMSE": m_huber['rmse']},
        {"model": "PEFT_Bottleneck", "CV_r": m_peft['r'], "CV_R2": m_peft['R2'], "CV_MAE": m_peft['mae'], "CV_RMSE": m_peft['rmse']},
        {"model": "GBDT_Transferred", "CV_r": m_gbdt['r'], "CV_R2": m_gbdt['R2'], "CV_MAE": m_gbdt['mae'], "CV_RMSE": m_gbdt['rmse']},
    ]
    df_res = pd.DataFrame(results)
    df_res.to_csv("results/stage15/transfer_cv_results.csv", index=False)
    print("\nTransfer & Fine-Tuning 5-Fold CV Scorecard:")
    print(df_res.to_string(index=False))

    # Save OOF and Benchmark predictions
    df_oof = pd.DataFrame({
        'mutation_id': df_tr_manifest['mutation_id'],
        'fold': folds,
        'y_true': y_tr,
        'pred_zeroshot': zs_oof,
        'pred_ridge': ridge_oof,
        'pred_huber': huber_oof,
        'pred_peft': peft_oof,
        'pred_gbdt': gbdt_oof,
    })
    df_oof.to_parquet("results/stage15/oof_transfer_predictions.parquet", index=False)

    df_bench = pd.DataFrame({
        'mutation_id': df_bm_manifest['mutation_id'],
        'y_true': y_bm,
        'pred_zeroshot': zs_bench,
        'pred_ridge': ridge_bench,
        'pred_huber': huber_bench,
        'pred_peft': peft_bench,
        'pred_gbdt': gbdt_bench,
    })
    df_bench.to_parquet("results/stage15/bench_transfer_predictions.parquet", index=False)

    print("\nSaved OOF and Benchmark transfer predictions to results/stage15/")
    print("=" * 80)


if __name__ == '__main__':
    main()
