"""
Stage 16 - Step 07: Cross-Dataset Transfer and PDB GroupKFold Evaluation
========================================================================
Per Stage 16 Requirements 18, 19, & 20:
  Transfers representations from the candidate pretrained expert pools
  to the project training set (N=850) under strict 5-fold PDB GroupKFold.
  
  Models Evaluated:
    Model A: Full 2,639 pool baseline (Stage 15 transfer)
    Model B: Robust-filtered pool transfer (Filtered Protein + DNA + Joint)
    Model C: Anomaly-weighted pool transfer
    Model D: High-confidence-only pool transfer
    Model E: Filtered pool + Stage 15 GBDT transfer architecture

Outputs:
  results/stage16/stage16_transfer_predictions.parquet
  results/stage16/transfer_cv_results.csv
"""

import os
import sys
import json
import importlib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import RidgeCV
import lightgbm as lgb

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

m_trans = importlib.import_module("scripts.stage15_transfer_reproduction.08_transfer_and_finetune")
extract_embeddings = m_trans.extract_embeddings


def evaluate_transfer_groupkfold(rep_tr, rep_bm, rep_raw_tr, rep_raw_bm, y_tr, y_bm, folds):
    """Evaluates 5-fold GroupKFold Ridge and GBDT transfer."""
    ridge_oof = np.zeros(len(y_tr))
    ridge_bm_preds = []

    gbdt_oof = np.zeros(len(y_tr))
    gbdt_bm_preds = []

    for f in range(5):
        val_mask = (folds == f)
        tr_mask = ~val_mask

        # Ridge on embeddings
        ridge = RidgeCV(alphas=np.logspace(-2, 4, 30))
        ridge.fit(rep_tr[tr_mask], y_tr[tr_mask])
        ridge_oof[val_mask] = ridge.predict(rep_tr[val_mask])
        ridge_bm_preds.append(ridge.predict(rep_bm))

        # GBDT on embeddings + raw literature features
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
        gbdt_bm_preds.append(lgb_mod.predict(rep_raw_bm))

    ridge_bm = np.mean(ridge_bm_preds, axis=0)
    gbdt_bm = np.mean(gbdt_bm_preds, axis=0)

    return ridge_oof, ridge_bm, gbdt_oof, gbdt_bm


def main():
    print("=" * 80)
    print("STAGE 16 - STEP 07: CROSS-DATASET TRANSFER & PDB GROUPKFOLD EVALUATION")
    print("=" * 80)

    # 1. Load data
    feat_dir = "data/stage15/features"
    tr_all = np.load(os.path.join(feat_dir, "train_all.npy"))
    bm_all = np.load(os.path.join(feat_dir, "bench_all.npy"))

    tr_samp = np.load(os.path.join(feat_dir, "train_sampdi.npy"))
    bm_samp = np.load(os.path.join(feat_dir, "bench_sampdi.npy"))
    tr_pnb = np.load(os.path.join(feat_dir, "train_pnbace.npy"))
    bm_pnb = np.load(os.path.join(feat_dir, "bench_pnbace.npy"))
    tr_dp = np.load(os.path.join(feat_dir, "train_deeppni.npy"))
    bm_dp = np.load(os.path.join(feat_dir, "bench_deeppni.npy"))
    tr_topo = np.load(os.path.join(feat_dir, "train_topoml.npy"))
    bm_topo = np.load(os.path.join(feat_dir, "bench_topoml.npy"))
    tr_dssr = np.load(os.path.join(feat_dir, "train_dssr.npy"))
    bm_dssr = np.load(os.path.join(feat_dir, "bench_dssr.npy"))
    tr_evo = np.load(os.path.join(feat_dir, "train_evo.npy"))
    bm_evo = np.load(os.path.join(feat_dir, "bench_evo.npy"))

    y_tr = np.load(os.path.join(feat_dir, "train_y.npy"))
    y_bm = np.load(os.path.join(feat_dir, "bench_y.npy"))

    df_tr_m = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    df_bm_m = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    folds = df_tr_m['fold'].values

    tr_prot_raw = np.column_stack([tr_samp, tr_pnb, tr_dp, tr_topo, tr_evo])
    bm_prot_raw = np.column_stack([bm_samp, bm_pnb, bm_dp, bm_topo, bm_evo])

    tr_dna_raw = np.column_stack([tr_dssr, tr_pnb, tr_dp, tr_topo])
    bm_dna_raw = np.column_stack([bm_dssr, bm_pnb, bm_dp, bm_topo])

    # 2. Model A: Full Pool Baseline (from Stage 15)
    print("\nLoading Model A (Full 2,639 Pool) Predictions...")
    df_s15_oof = pd.read_parquet("results/stage15/oof_transfer_predictions.parquet")
    df_s15_bm = pd.read_parquet("results/stage15/bench_transfer_predictions.parquet")

    oof_ridge_a = df_s15_oof['pred_ridge'].values
    bm_ridge_a = df_s15_bm['pred_ridge'].values
    oof_gbdt_a = df_s15_oof['pred_gbdt'].values
    bm_gbdt_a = df_s15_bm['pred_gbdt'].values

    # 3. Model B: Robust-Filtered Pool Transfer
    print("\nExtracting Model B (Filtered Pool) Representations...")
    prot_ckpt_b = torch.load("models/stage16/filtered_protein_model.pt", weights_only=False)
    dna_ckpt_b = torch.load("models/stage16/filtered_dna_model.pt", weights_only=False)
    joint_ckpt_b = torch.load("models/stage16/filtered_joint_model.pt", weights_only=False)

    emb_pb_tr, _ = extract_embeddings(prot_ckpt_b, tr_prot_raw)
    emb_pb_bm, _ = extract_embeddings(prot_ckpt_b, bm_prot_raw)
    emb_db_tr, _ = extract_embeddings(dna_ckpt_b, tr_dna_raw)
    emb_db_bm, _ = extract_embeddings(dna_ckpt_b, bm_dna_raw)
    emb_jb_tr, _ = extract_embeddings(joint_ckpt_b, tr_all, is_joint=True)
    emb_jb_bm, _ = extract_embeddings(joint_ckpt_b, bm_all, is_joint=True)

    rep_tr_b = np.column_stack([emb_pb_tr, emb_db_tr, emb_jb_tr])
    rep_bm_b = np.column_stack([emb_pb_bm, emb_db_bm, emb_jb_bm])
    rep_raw_tr_b = np.column_stack([rep_tr_b, tr_all])
    rep_raw_bm_b = np.column_stack([rep_bm_b, bm_all])

    print("Evaluating Model B 5-Fold GroupKFold...")
    oof_ridge_b, bm_ridge_b, oof_gbdt_b, bm_gbdt_b = evaluate_transfer_groupkfold(
        rep_tr_b, rep_bm_b, rep_raw_tr_b, rep_raw_bm_b, y_tr, y_bm, folds
    )

    # 4. Model C: Anomaly-Weighted Transfer
    print("\nExtracting Model C (Weighted Joint) Representations...")
    joint_ckpt_c = torch.load("models/stage16/weighted_joint_model.pt", weights_only=False)
    emb_jc_tr, _ = extract_embeddings(joint_ckpt_c, tr_all, is_joint=True)
    emb_jc_bm, _ = extract_embeddings(joint_ckpt_c, bm_all, is_joint=True)

    rep_tr_c = emb_jc_tr
    rep_bm_c = emb_jc_bm
    rep_raw_tr_c = np.column_stack([rep_tr_c, tr_all])
    rep_raw_bm_c = np.column_stack([rep_bm_c, bm_all])

    print("Evaluating Model C 5-Fold GroupKFold...")
    oof_ridge_c, bm_ridge_c, oof_gbdt_c, bm_gbdt_c = evaluate_transfer_groupkfold(
        rep_tr_c, rep_bm_c, rep_raw_tr_c, rep_raw_bm_c, y_tr, y_bm, folds
    )

    # 5. Model D: High-Confidence-Only Transfer
    print("\nExtracting Model D (High-Confidence Joint) Representations...")
    joint_ckpt_d = torch.load("models/stage16/high_confidence_joint_model.pt", weights_only=False)
    emb_jd_tr, _ = extract_embeddings(joint_ckpt_d, tr_all, is_joint=True)
    emb_jd_bm, _ = extract_embeddings(joint_ckpt_d, bm_all, is_joint=True)

    rep_tr_d = emb_jd_tr
    rep_bm_d = emb_jd_bm
    rep_raw_tr_d = np.column_stack([rep_tr_d, tr_all])
    rep_raw_bm_d = np.column_stack([rep_bm_d, bm_all])

    print("Evaluating Model D 5-Fold GroupKFold...")
    oof_ridge_d, bm_ridge_d, oof_gbdt_d, bm_gbdt_d = evaluate_transfer_groupkfold(
        rep_tr_d, rep_bm_d, rep_raw_tr_d, rep_raw_bm_d, y_tr, y_bm, folds
    )

    # 6. Assemble Comparative Scorecard
    models_to_eval = [
        ("Model_A_Full_Ridge", oof_ridge_a, bm_ridge_a),
        ("Model_A_Full_GBDT", oof_gbdt_a, bm_gbdt_a),
        ("Model_B_Filtered_Ridge", oof_ridge_b, bm_ridge_b),
        ("Model_B_Filtered_GBDT (Model E)", oof_gbdt_b, bm_gbdt_b),
        ("Model_C_Weighted_Ridge", oof_ridge_c, bm_ridge_c),
        ("Model_C_Weighted_GBDT", oof_gbdt_c, bm_gbdt_c),
        ("Model_D_HighConf_Ridge", oof_ridge_d, bm_ridge_d),
        ("Model_D_HighConf_GBDT", oof_gbdt_d, bm_gbdt_d)
    ]

    cv_records = []
    sst_fixed = 1444.0118

    for name, oof_p, bm_p in models_to_eval:
        m_oof = compute_metrics(y_tr, oof_p)
        m_bm = compute_metrics(y_bm, bm_p)
        sse_bm = float(np.sum((y_bm - bm_p) ** 2))
        cap_r2_bm = 1.0 - (sse_bm / sst_fixed)

        cv_records.append({
            "model": name,
            "OOF_R2": round(float(m_oof['R2']), 4),
            "OOF_r": round(float(m_oof['r']), 4),
            "OOF_MAE": round(float(m_oof['mae']), 4),
            "OOF_RMSE": round(float(m_oof['rmse']), 4),
            "Bench_Capital_R2": round(cap_r2_bm, 4),
            "Bench_r": round(float(m_bm['r']), 4),
            "Bench_r2": round(float(m_bm['r2']), 4),
            "Bench_MAE": round(float(m_bm['mae']), 4),
            "Bench_RMSE": round(float(m_bm['rmse']), 4),
            "Bench_SSE": round(sse_bm, 4)
        })

    df_cv = pd.DataFrame(cv_records)
    df_cv.to_csv("results/stage16/transfer_cv_results.csv", index=False)

    print("\nTransfer & GroupKFold Comparative Scorecard:")
    print(df_cv[["model", "OOF_r", "OOF_R2", "Bench_r", "Bench_Capital_R2", "Bench_SSE"]].to_string(index=False))

    # 7. Save full predictions parquet
    df_preds = pd.DataFrame({
        "mutation_id": df_bm_m['mutation_id'],
        "y_true": y_bm,
        "pred_model_a_ridge": bm_ridge_a,
        "pred_model_a_gbdt": bm_gbdt_a,
        "pred_model_b_ridge": bm_ridge_b,
        "pred_model_b_gbdt": bm_gbdt_b,
        "pred_model_c_ridge": bm_ridge_c,
        "pred_model_c_gbdt": bm_gbdt_c,
        "pred_model_d_ridge": bm_ridge_d,
        "pred_model_d_gbdt": bm_gbdt_d,
    })
    df_preds.to_parquet("results/stage16/stage16_transfer_predictions.parquet", index=False)

    print(f"\nSaved transfer predictions to: results/stage16/stage16_transfer_predictions.parquet")
    print("=" * 80)


if __name__ == '__main__':
    main()
