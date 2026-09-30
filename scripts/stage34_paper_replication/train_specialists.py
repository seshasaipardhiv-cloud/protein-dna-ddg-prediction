"""
Stage 34 — Step 08: Train Protein & DNA Specialists + OOF Gating
================================================================
Trains dedicated specialists:
1. Protein Specialist: Trained specifically on protein mutations (N=1180)
2. DNA Specialist: Trained specifically on DNA mutations (N=450)
3. Learns convex OOF gating weights: y = w_g * y_global + w_s * y_specialist
4. Generates benchmark predictions.
Saves:
- data/stage34/specialist_oof_and_bench_preds.npz
- results/stage34/stage34_specialist_predictions.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage34 import (
    ProteinSpecialistModel,
    DNASpecialistModel,
    SpecialistGatingModel,
    compute_metrics,
)


def main():
    print("=" * 80)
    print("STAGE 34 — STEP 08: TRAIN SPECIALISTS & OOF GATING")
    print("=" * 80)

    os.makedirs("data/stage34", exist_ok=True)
    os.makedirs("results/stage34", exist_ok=True)

    # 1. Load Data
    X_train = pd.read_parquet("data/stage34/pda_features_train.parquet")
    X_bench = pd.read_parquet("data/stage34/pda_features_bench.parquet")
    meta_train = pd.read_parquet("data/stage34/training_all_mutations.parquet")
    meta_bench = pd.read_parquet("data/stage33/gated_meta_bench.parquet")

    y_train = meta_train['target'].values
    is_dna_tr = meta_train['is_dna'].values.astype(bool)
    is_prot_tr = ~is_dna_tr

    is_dna_bm = meta_bench['is_dna'].values.astype(bool)
    is_prot_bm = ~is_dna_bm

    groups_train = meta_train['pdb_id'].values

    # Load global PDA model OOF predictions
    pda_data = np.load("data/stage34/pda_oof_and_bench_preds.npz")
    y_global_oof = pda_data['oof_level3']
    y_global_bench = pda_data['bench_preds']

    # 2. Train Protein Specialist (5-Fold GroupKFold)
    print(f"\nTraining Protein Specialist on N={is_prot_tr.sum()} protein mutations...")
    oof_prot = np.zeros(is_prot_tr.sum(), dtype=np.float32)
    X_prot = X_train[is_prot_tr].reset_index(drop=True)
    y_prot = y_train[is_prot_tr]
    groups_prot = groups_train[is_prot_tr]

    gkf = GroupKFold(n_splits=5)
    for fold, (tr_idx, val_idx) in enumerate(gkf.split(X_prot, groups=groups_prot)):
        p_model = ProteinSpecialistModel(n_estimators=120, max_depth=4, learning_rate=0.05, random_state=42 + fold)
        p_model.fit(X_prot.iloc[tr_idx], y_prot[tr_idx])
        oof_prot[val_idx] = p_model.predict(X_prot.iloc[val_idx])

    m_prot = compute_metrics(y_prot, oof_prot, sst=np.sum((y_prot - np.mean(y_prot))**2))
    print(f"  Protein Specialist OOF: Pearson r = {m_prot['r']:.4f}, MAE = {m_prot['mae']:.4f}, R² = {m_prot['r2']:.4f}")

    # Full Protein Specialist Benchmark
    full_prot_model = ProteinSpecialistModel(n_estimators=150, max_depth=4, learning_rate=0.05, random_state=42)
    full_prot_model.fit(X_prot, y_prot)
    bench_prot_pred = full_prot_model.predict(X_bench)

    # 3. Train DNA Specialist (5-Fold GroupKFold)
    print(f"\nTraining DNA Specialist on N={is_dna_tr.sum()} DNA mutations...")
    oof_dna = np.zeros(is_dna_tr.sum(), dtype=np.float32)
    X_dna = X_train[is_dna_tr].reset_index(drop=True)
    y_dna = y_train[is_dna_tr]
    groups_dna = groups_train[is_dna_tr]

    for fold, (tr_idx, val_idx) in enumerate(gkf.split(X_dna, groups=groups_dna)):
        d_model = DNASpecialistModel(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42 + fold)
        d_model.fit(X_dna.iloc[tr_idx], y_dna[tr_idx])
        oof_dna[val_idx] = d_model.predict(X_dna.iloc[val_idx])

    m_dna = compute_metrics(y_dna, oof_dna, sst=np.sum((y_dna - np.mean(y_dna))**2))
    print(f"  DNA Specialist OOF: Pearson r = {m_dna['r']:.4f}, MAE = {m_dna['mae']:.4f}, R² = {m_dna['r2']:.4f}")

    # Full DNA Specialist Benchmark
    full_dna_model = DNASpecialistModel(n_estimators=120, max_depth=3, learning_rate=0.05, random_state=42)
    full_dna_model.fit(X_dna, y_dna)
    bench_dna_pred = full_dna_model.predict(X_bench)

    # 4. Fit Convex OOF Gating Model
    print("\nFitting Convex OOF Gating Model (Global vs Specialists)...")
    # For protein
    gater_prot = SpecialistGatingModel()
    gater_prot.fit_oof(y_prot, y_global_oof[is_prot_tr], oof_prot)
    print(f"  Protein Gating: w_global = {gater_prot.w_global:.4f}, w_specialist = {gater_prot.w_specialist:.4f}")

    # For DNA
    gater_dna = SpecialistGatingModel()
    gater_dna.fit_oof(y_dna, y_global_oof[is_dna_tr], oof_dna)
    print(f"  DNA Gating:     w_global = {gater_dna.w_global:.4f}, w_specialist = {gater_dna.w_specialist:.4f}")

    # Produce Gated OOF & Benchmark Predictions
    oof_gated = y_global_oof.copy()
    oof_gated[is_prot_tr] = gater_prot.predict(y_global_oof[is_prot_tr], oof_prot)
    oof_gated[is_dna_tr] = gater_dna.predict(y_global_oof[is_dna_tr], oof_dna)

    bench_gated = y_global_bench.copy()
    bench_gated[is_prot_bm] = gater_prot.predict(y_global_bench[is_prot_bm], bench_prot_pred[is_prot_bm])
    bench_gated[is_dna_bm] = gater_dna.predict(y_global_bench[is_dna_bm], bench_dna_pred[is_dna_bm])

    np.savez_compressed(
        "data/stage34/specialist_oof_and_bench_preds.npz",
        oof_prot=oof_prot,
        oof_dna=oof_dna,
        oof_gated=oof_gated,
        bench_prot=bench_prot_pred,
        bench_dna=bench_dna_pred,
        bench_gated=bench_gated,
        w_prot_global=gater_prot.w_global,
        w_prot_spec=gater_prot.w_specialist,
        w_dna_global=gater_dna.w_global,
        w_dna_spec=gater_dna.w_specialist,
    )

    df_spec_preds = meta_bench[['canonical_mutation_key', 'pdb_id', 'is_dna']].copy()
    df_spec_preds['pred_global'] = y_global_bench
    df_spec_preds['pred_prot_spec'] = bench_prot_pred
    df_spec_preds['pred_dna_spec'] = bench_dna_pred
    df_spec_preds['pred_gated'] = bench_gated
    df_spec_preds.to_csv("results/stage34/stage34_specialist_predictions.csv", index=False)

    print("\nStep 08 completed successfully.\n")


if __name__ == "__main__":
    main()
