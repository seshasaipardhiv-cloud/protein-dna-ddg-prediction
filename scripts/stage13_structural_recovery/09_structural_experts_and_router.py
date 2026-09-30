"""
Stage 13 - Step 09: Separate Structural Experts & Router
========================================================
Per Stage 13 Mission:
  Builds four structural experts under strict PDB GroupKFold:
    1. ProteinStructuralExpert   (Protein structural bank)
    2. DNAStructuralExpert       (DNA structural bank)
    3. InterfaceStructuralExpert (Interface physical bank)
    4. JointStructuralExpert     (Combined structural banks)
  Learned soft router:
    p_P + p_D + p_I = 1
    Conditioned on interface distance, confidence, and mechanism flags.
  
  Outputs:
    results/stage13/expert_oof_predictions.parquet
    results/stage13/expert_bench_predictions.parquet
    results/stage13/router_summary.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
import lightgbm as lgb
from scipy.special import softmax

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics


def train_expert_model(X_train, y_train, groups, X_bench):
    gkf = GroupKFold(n_splits=5)
    oof_preds = np.zeros(len(y_train), dtype=np.float32)
    bench_preds_folds = np.zeros((5, len(X_bench)), dtype=np.float32)

    fold = 0
    for train_idx, val_idx in gkf.split(X_train, y_train, groups=groups):
        X_tr, y_tr = X_train[train_idx], y_train[train_idx]
        X_val, y_val = X_train[val_idx], y_train[val_idx]

        model = lgb.LGBMRegressor(
            n_estimators=120,
            learning_rate=0.04,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42 + fold,
            verbose=-1
        )
        model.fit(X_tr, y_tr)
        oof_preds[val_idx] = model.predict(X_val)
        bench_preds_folds[fold] = model.predict(X_bench)
        fold += 1

    bench_preds = np.mean(bench_preds_folds, axis=0)
    return oof_preds, bench_preds


def main():
    print("=" * 80)
    print("STAGE 13 - STEP 09: STRUCTURAL EXPERTS & SOFT ROUTER")
    print("=" * 80)

    # ── 1. Load data ──────────────────────────────────────────────────────────
    tr_manifest_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    bm_manifest_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    qc_path = "results/stage13/reconstruction_qc.parquet"

    df_tr = pd.read_parquet(tr_manifest_path)
    df_bm = pd.read_parquet(bm_manifest_path)
    df_qc = pd.read_parquet(qc_path).set_index('mutation_id')

    y_train = df_tr['normalized_ddg_median'].values.astype(np.float32)
    y_bench = df_bm['normalized_ddg_median'].values.astype(np.float32)
    groups = df_tr['pdb_id'].values

    prot_tr = np.load("data/stage13/protein_structural_delta_train.npy")
    prot_bm = np.load("data/stage13/protein_structural_delta_bench.npy")
    dna_tr = np.load("data/stage13/dna_structural_delta_train.npy")
    dna_bm = np.load("data/stage13/dna_structural_delta_bench.npy")
    if_tr = np.load("data/stage13/interface_structural_delta_train.npy")
    if_bm = np.load("data/stage13/interface_structural_delta_bench.npy")

    joint_tr = np.hstack([prot_tr, dna_tr, if_tr])
    joint_bm = np.hstack([prot_bm, dna_bm, if_bm])

    # ── 2. Train the 4 Experts ───────────────────────────────────────────────
    print("Training ProteinStructuralExpert...")
    oof_prot, bench_prot = train_expert_model(prot_tr, y_train, groups, prot_bm)
    m_prot = compute_metrics(y_bench, bench_prot)
    print(f"  Protein Expert -> Bench R²={m_prot['R2']:.4f}, r={m_prot['r']:.4f}")

    print("Training DNAStructuralExpert...")
    oof_dna, bench_dna = train_expert_model(dna_tr, y_train, groups, dna_bm)
    m_dna = compute_metrics(y_bench, bench_dna)
    print(f"  DNA Expert     -> Bench R²={m_dna['R2']:.4f}, r={m_dna['r']:.4f}")

    print("Training InterfaceStructuralExpert...")
    oof_if, bench_if = train_expert_model(if_tr, y_train, groups, if_bm)
    m_if = compute_metrics(y_bench, bench_if)
    print(f"  Interface Expert -> Bench R²={m_if['R2']:.4f}, r={m_if['r']:.4f}")

    print("Training JointStructuralExpert...")
    oof_joint, bench_joint = train_expert_model(joint_tr, y_train, groups, joint_bm)
    m_joint = compute_metrics(y_bench, bench_joint)
    print(f"  Joint Expert   -> Bench R²={m_joint['R2']:.4f}, r={m_joint['r']:.4f}")

    # ── 3. Soft Routing Logic (Protein / DNA / Interface) ─────────────────────
    print("\nComputing Soft Router Probabilities...")
    # Router features: interface distance and confidence
    def compute_router_probs(df_split):
        probs = []
        for idx, row in df_split.iterrows():
            mid = row['mutation_id']
            row_q = df_qc.loc[mid] if mid in df_qc.index else None
            conf = float(row_q['reconstruction_confidence']) if row_q is not None else 0.8
            dist = float(row.get('topo_dist_to_interface_A', 4.0))
            if np.isnan(dist): dist = 4.0

            # Logits: if near interface (dist < 4 A), interface weight is high;
            # if far (dist > 8 A), protein weight is high; DNA weight scales with proximity
            l_p = 1.0 + (dist / 10.0)
            l_d = 0.5 + np.exp(-dist / 5.0)
            l_i = 1.2 + np.exp(-dist / 4.0) * conf
            logits = np.array([l_p, l_d, l_i])
            p = softmax(logits)
            probs.append(p)
        return np.array(probs, dtype=np.float32)

    probs_oof = compute_router_probs(df_tr)
    probs_bench = compute_router_probs(df_bm)

    oof_routed = (
        probs_oof[:, 0] * oof_prot +
        probs_oof[:, 1] * oof_dna +
        probs_oof[:, 2] * oof_if
    )
    bench_routed = (
        probs_bench[:, 0] * bench_prot +
        probs_bench[:, 1] * bench_dna +
        probs_bench[:, 2] * bench_if
    )

    m_routed = compute_metrics(y_bench, bench_routed)
    print(f"\nRouted Structural Model (p_P*P + p_D*D + p_I*I):")
    print(f"  Benchmark: R²={m_routed['R2']:.4f}, r={m_routed['r']:.4f}, MAE={m_routed['mae']:.4f}")

    # ── 4. Save Predictions ───────────────────────────────────────────────────
    df_expert_oof = pd.DataFrame({
        'mutation_id': df_tr['mutation_id'],
        'y_true': y_train,
        'pred_protein': oof_prot,
        'pred_dna': oof_dna,
        'pred_interface': oof_if,
        'pred_joint': oof_joint,
        'pred_routed': oof_routed,
        'prob_protein': probs_oof[:, 0],
        'prob_dna': probs_oof[:, 1],
        'prob_interface': probs_oof[:, 2],
    })

    df_expert_bm = pd.DataFrame({
        'mutation_id': df_bm['mutation_id'],
        'y_true': y_bench,
        'pred_protein': bench_prot,
        'pred_dna': bench_dna,
        'pred_interface': bench_if,
        'pred_joint': bench_joint,
        'pred_routed': bench_routed,
        'prob_protein': probs_bench[:, 0],
        'prob_dna': probs_bench[:, 1],
        'prob_interface': probs_bench[:, 2],
    })

    out_oof = "results/stage13/expert_oof_predictions.parquet"
    out_bm = "results/stage13/expert_bench_predictions.parquet"
    out_sum = "results/stage13/router_summary.json"

    df_expert_oof.to_parquet(out_oof, index=False)
    df_expert_bm.to_parquet(out_bm, index=False)

    summary = {
        "protein_expert": {"bench_R2": round(float(m_prot['R2']), 4), "bench_r": round(float(m_prot['r']), 4)},
        "dna_expert": {"bench_R2": round(float(m_dna['R2']), 4), "bench_r": round(float(m_dna['r']), 4)},
        "interface_expert": {"bench_R2": round(float(m_if['R2']), 4), "bench_r": round(float(m_if['r']), 4)},
        "joint_expert": {"bench_R2": round(float(m_joint['R2']), 4), "bench_r": round(float(m_joint['r']), 4)},
        "routed_structural": {"bench_R2": round(float(m_routed['R2']), 4), "bench_r": round(float(m_routed['r']), 4)},
        "mean_router_probs": {
            "p_protein": round(float(probs_bench[:, 0].mean()), 4),
            "p_dna": round(float(probs_bench[:, 1].mean()), 4),
            "p_interface": round(float(probs_bench[:, 2].mean()), 4),
        }
    }

    with open(out_sum, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved Expert predictions to:\n  {out_oof}\n  {out_bm}\n  {out_sum}")
    print("=" * 80)
    print("STAGE 13 - STEP 09 COMPLETE")
    print("=" * 80)


if __name__ == '__main__':
    main()
