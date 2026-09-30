"""
Stage 14 - Step 07: Structure + Energy Specialized Experts
==========================================================
Per Stage 14 Sections 17-18:
  Builds four specialized experts under strict 5-fold PDB GroupKFold:
    1. ProteinEnergyExpert   (Protein structure + vdW/elec/solvation energy + ESM)
    2. DNAEnergyExpert       (DNA structure + base-stacking & groove energy)
    3. InterfaceEnergyExpert (Interface structure + interface energy budget & pairing)
    4. JointEnergyExpert     (Full multimodal structure + thermodynamics + evolution)
  Direct raw DeltaDeltaG supervision.
  
  Outputs:
    results/stage14/energy_oof_predictions.parquet
    results/stage14/energy_bench_predictions.parquet
    results/stage14/energy_expert_summary.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
import lightgbm as lgb

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics


def train_expert(X_train, y_train, groups, X_bench, name="Expert"):
    gkf = GroupKFold(n_splits=5)
    oof_preds = np.zeros(len(y_train), dtype=np.float32)
    bench_preds_folds = np.zeros((5, len(X_bench)), dtype=np.float32)

    fold = 0
    for train_idx, val_idx in gkf.split(X_train, y_train, groups=groups):
        X_tr, y_tr = X_train[train_idx], y_train[train_idx]
        X_val, y_val = X_train[val_idx], y_train[val_idx]

        model = lgb.LGBMRegressor(
            n_estimators=130,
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
    print("STAGE 14 - STEP 07: STRUCTURE + ENERGY EXPERTS")
    print("=" * 80)

    tr_manifest_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    bm_manifest_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"

    df_tr = pd.read_parquet(tr_manifest_path)
    df_bm = pd.read_parquet(bm_manifest_path)

    y_train = df_tr['normalized_ddg_median'].values.astype(np.float32)
    y_bench = df_bm['normalized_ddg_median'].values.astype(np.float32)
    groups = df_tr['pdb_id'].values

    # Load banks
    prot_tr = np.load("data/stage13/protein_structural_delta_train.npy")
    prot_bm = np.load("data/stage13/protein_structural_delta_bench.npy")

    dna_tr = np.load("data/stage13/dna_structural_delta_train.npy")
    dna_bm = np.load("data/stage13/dna_structural_delta_bench.npy")

    if_tr = np.load("data/stage13/interface_structural_delta_train.npy")
    if_bm = np.load("data/stage13/interface_structural_delta_bench.npy")

    th_tr = np.load("data/stage14/thermodynamic_perturbations_train.npy")
    th_bm = np.load("data/stage14/thermodynamic_perturbations_bench.npy")

    conf_tr = np.load("data/stage14/conformer_ensemble_train.npy")
    conf_bm = np.load("data/stage14/conformer_ensemble_bench.npy")

    ev_tr = np.load("data/stage14/evolutionary_priors_train.npy")
    ev_bm = np.load("data/stage14/evolutionary_priors_bench.npy")

    # Feature subsets for each expert
    # 1. Protein Energy: prot struct + thermo energy + evol
    X_prot_tr = np.hstack([prot_tr, th_tr, ev_tr[:, :10]])
    X_prot_bm = np.hstack([prot_bm, th_bm, ev_bm[:, :10]])

    # 2. DNA Energy: dna struct + conf energy
    X_dna_tr = np.hstack([dna_tr, conf_tr])
    X_dna_bm = np.hstack([dna_bm, conf_bm])

    # 3. Interface Energy: interface struct + thermo energy
    X_if_tr = np.hstack([if_tr, th_tr])
    X_if_bm = np.hstack([if_bm, th_bm])

    # 4. Joint Energy: everything
    X_joint_tr = np.hstack([prot_tr, dna_tr, if_tr, th_tr, conf_tr, ev_tr[:, :10]])
    X_joint_bm = np.hstack([prot_bm, dna_bm, if_bm, th_bm, conf_bm, ev_bm[:, :10]])

    print("Training ProteinEnergyExpert...")
    oof_prot, bm_prot = train_expert(X_prot_tr, y_train, groups, X_prot_bm, "ProteinEnergy")
    m_prot = compute_metrics(y_bench, bm_prot)
    print(f"  Protein Energy Expert -> Bench R²={m_prot['R2']:.4f}, r={m_prot['r']:.4f}")

    print("Training DNAEnergyExpert...")
    oof_dna, bm_dna = train_expert(X_dna_tr, y_train, groups, X_dna_bm, "DNAEnergy")
    m_dna = compute_metrics(y_bench, bm_dna)
    print(f"  DNA Energy Expert     -> Bench R²={m_dna['R2']:.4f}, r={m_dna['r']:.4f}")

    print("Training InterfaceEnergyExpert...")
    oof_if, bm_if = train_expert(X_if_tr, y_train, groups, X_if_bm, "InterfaceEnergy")
    m_if = compute_metrics(y_bench, bm_if)
    print(f"  Interface Energy Expert -> Bench R²={m_if['R2']:.4f}, r={m_if['r']:.4f}")

    print("Training JointEnergyExpert...")
    oof_joint, bm_joint = train_expert(X_joint_tr, y_train, groups, X_joint_bm, "JointEnergy")
    m_joint = compute_metrics(y_bench, bm_joint)
    print(f"  Joint Energy Expert   -> Bench R²={m_joint['R2']:.4f}, r={m_joint['r']:.4f}")

    # Save predictions
    df_oof = pd.DataFrame({
        'mutation_id': df_tr['mutation_id'],
        'y_true': y_train,
        'pred_protein_energy': oof_prot,
        'pred_dna_energy': oof_dna,
        'pred_interface_energy': oof_if,
        'pred_joint_energy': oof_joint,
    })

    df_bm_out = pd.DataFrame({
        'mutation_id': df_bm['mutation_id'],
        'y_true': y_bench,
        'pred_protein_energy': bm_prot,
        'pred_dna_energy': bm_dna,
        'pred_interface_energy': bm_if,
        'pred_joint_energy': bm_joint,
    })

    out_oof = "results/stage14/energy_oof_predictions.parquet"
    out_bm = "results/stage14/energy_bench_predictions.parquet"
    df_oof.to_parquet(out_oof, index=False)
    df_bm_out.to_parquet(out_bm, index=False)

    summary = {
        "protein_energy_expert": {"bench_R2": round(float(m_prot['R2']), 4), "bench_r": round(float(m_prot['r']), 4)},
        "dna_energy_expert": {"bench_R2": round(float(m_dna['R2']), 4), "bench_r": round(float(m_dna['r']), 4)},
        "interface_energy_expert": {"bench_R2": round(float(m_if['R2']), 4), "bench_r": round(float(m_if['r']), 4)},
        "joint_energy_expert": {"bench_R2": round(float(m_joint['R2']), 4), "bench_r": round(float(m_joint['r']), 4)},
    }
    out_sum = "results/stage14/energy_expert_summary.json"
    with open(out_sum, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved Energy Expert Predictions:")
    print(f"  {out_oof}")
    print(f"  {out_bm}")
    print(f"  {out_sum}")
    print("=" * 80)
    print("STAGE 14 - STEP 07 COMPLETE")
    print("=" * 80)


if __name__ == '__main__':
    main()
