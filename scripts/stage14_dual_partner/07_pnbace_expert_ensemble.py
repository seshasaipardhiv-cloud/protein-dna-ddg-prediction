"""
Stage 14 - Step 07: PNBACE-Style Specialized 18-Expert XGBoost Ensemble
========================================================================
Per Stage 14 Requirement 6:
  Builds 18 specialized XGBoost regression experts organized by:
    - Partner: Protein vs DNA
    - Energy component: vdW, Electrostatics, Solvation, H-bond, Stacking
    - Spatial scale: Local vs Interface
    - Mutation mechanism: Charge-flip, Hydrophobic burial, Aromatic, Pro/Gly, Energy flow, Interface concentration
  
  Strict 5-fold PDB GroupKFold cross-validation:
    - 0 benchmark leakage
    - Generates 18 OOF predictions (850, 18) and 18 benchmark predictions (976, 18)
    - Records individual expert R², r, and SSE

Outputs:
  results/stage14/pnbace_expert_oof_predictions.parquet
  results/stage14/pnbace_expert_bench_predictions.parquet
  results/stage14/pnbace_expert_performance.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
import xgboost as xgb

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics


def train_single_expert(X_tr, y_tr, groups, X_bm, expert_name, seed=42):
    gkf = GroupKFold(n_splits=5)
    oof_preds = np.zeros(len(y_tr), dtype=np.float32)
    bm_preds_folds = np.zeros((5, len(X_bm)), dtype=np.float32)

    fold = 0
    for train_idx, val_idx in gkf.split(X_tr, y_tr, groups=groups):
        X_train_f, y_train_f = X_tr[train_idx], y_tr[train_idx]
        X_val_f, y_val_f = X_tr[val_idx], y_tr[val_idx]

        reg = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.035,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed + fold,
            verbosity=0
        )
        reg.fit(X_train_f, y_train_f)
        oof_preds[val_idx] = reg.predict(X_val_f)
        bm_preds_folds[fold] = reg.predict(X_bm)
        fold += 1

    bm_preds = np.mean(bm_preds_folds, axis=0)
    return oof_preds, bm_preds


def main():
    print("=" * 80)
    print("STAGE 14 - STEP 07: PNBACE-STYLE 18-EXPERT XGBOOST ENSEMBLE")
    print("=" * 80)

    # 1. Load data
    tr_manifest_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    bm_manifest_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"

    df_tr = pd.read_parquet(tr_manifest_path)
    df_bm = pd.read_parquet(bm_manifest_path)

    y_train = df_tr['normalized_ddg_median'].values.astype(np.float32)
    y_bench = df_bm['normalized_ddg_median'].values.astype(np.float32)
    groups = df_tr['pdb_id'].values

    # Load feature banks
    sampdi_tr = np.load("data/stage14/sampdi_protein_features_train.npy")
    sampdi_bm = np.load("data/stage14/sampdi_protein_features_bench.npy")

    dssr_tr = np.load("data/stage14/dssr_dna_features_train.npy")
    dssr_bm = np.load("data/stage14/dssr_dna_features_bench.npy")

    pnbace_tr = np.load("data/stage14/pnbace_energy_network_train.npy")
    pnbace_bm = np.load("data/stage14/pnbace_energy_network_bench.npy")

    topo_tr = np.load("data/stage14/topoml_topology_train.npy")
    topo_bm = np.load("data/stage14/topoml_topology_bench.npy")

    evo_tr = np.load("data/stage14/evolutionary_microenvironment_train.npy")
    evo_bm = np.load("data/stage14/evolutionary_microenvironment_bench.npy")

    # Define the 18 specialized experts by slicing specific feature subspaces:
    # Feature bank indices:
    # sampdi: 0..2 contacts, 3..5 base_hb, 6..8 phos_hb, 9..11 stacking, 12..14 rsa, 15 depth, 16..18 sec, 19..22 evo, 23..29 chem, 30..31 ctx
    # dssr: 0..17 wt_geom, 18..35 mut_geom, 36..53 delta_geom, 54..61 context
    # pnbace: 0..4 wt_energies, 5..14 wt_topo, 15..19 mut_energies, 20..29 mut_topo, 30..34 delta_energies, 35..44 delta_topo
    # evo: 0..127 esm, 128..135 alignment/evo, 136..140 energy, 141..143 pack, 144..146 sb, 147..150 hb, 151..160 cond

    expert_definitions = {
        # 1. Protein local steric/vdW
        "exp_prot_local_vdw": (
            np.concatenate([sampdi_tr[:, [24, 15, 30]], evo_tr[:, [137, 141, 142, 143]]], axis=1),
            np.concatenate([sampdi_bm[:, [24, 15, 30]], evo_bm[:, [137, 141, 142, 143]]], axis=1)
        ),
        # 2. Protein local electrostatics
        "exp_prot_local_elec": (
            np.concatenate([sampdi_tr[:, [23, 29]], evo_tr[:, [136, 144, 145, 146]]], axis=1),
            np.concatenate([sampdi_bm[:, [23, 29]], evo_bm[:, [136, 144, 145, 146]]], axis=1)
        ),
        # 3. Protein local desolvation
        "exp_prot_local_solv": (
            np.concatenate([sampdi_tr[:, [12, 13, 14, 25]], evo_tr[:, [138, 133]]], axis=1),
            np.concatenate([sampdi_bm[:, [12, 13, 14, 25]], evo_bm[:, [138, 133]]], axis=1)
        ),
        # 4. Protein local H-bonds
        "exp_prot_local_hbond": (
            np.concatenate([sampdi_tr[:, [16, 17, 18]], evo_tr[:, [139, 147, 148, 149]]], axis=1),
            np.concatenate([sampdi_bm[:, [16, 17, 18]], evo_bm[:, [139, 147, 148, 149]]], axis=1)
        ),
        # 5. Protein interface electrostatics
        "exp_prot_if_elec": (
            np.concatenate([sampdi_tr[:, [6, 7, 8, 30]], pnbace_tr[:, [0, 15, 30]], evo_tr[:, [144, 145, 146]]], axis=1),
            np.concatenate([sampdi_bm[:, [6, 7, 8, 30]], pnbace_bm[:, [0, 15, 30]], evo_bm[:, [144, 145, 146]]], axis=1)
        ),
        # 6. Protein interface contacts
        "exp_prot_if_contacts": (
            np.concatenate([sampdi_tr[:, [0, 1, 2, 30]], pnbace_tr[:, [44]]], axis=1),
            np.concatenate([sampdi_bm[:, [0, 1, 2, 30]], pnbace_bm[:, [44]]], axis=1)
        ),
        # 7. Protein interface stacking
        "exp_prot_if_stacking": (
            np.concatenate([sampdi_tr[:, [9, 10, 11, 3, 4, 5]]], axis=1),
            np.concatenate([sampdi_bm[:, [9, 10, 11, 3, 4, 5]]], axis=1)
        ),
        # 8. DNA base-pair translations
        "exp_dna_basepair_trans": (
            dssr_tr[:, [0, 1, 2, 18, 19, 20, 36, 37, 38]],
            dssr_bm[:, [0, 1, 2, 18, 19, 20, 36, 37, 38]]
        ),
        # 9. DNA base-pair rotations
        "exp_dna_basepair_rot": (
            dssr_tr[:, [3, 4, 5, 21, 22, 23, 39, 40, 41]],
            dssr_bm[:, [3, 4, 5, 21, 22, 23, 39, 40, 41]]
        ),
        # 10. DNA base-pair step geometry
        "exp_dna_step_geom": (
            dssr_tr[:, [6, 7, 8, 9, 10, 11, 24, 25, 26, 27, 28, 29, 42, 43, 44, 45, 46, 47]],
            dssr_bm[:, [6, 7, 8, 9, 10, 11, 24, 25, 26, 27, 28, 29, 42, 43, 44, 45, 46, 47]]
        ),
        # 11. DNA helical axis deformation
        "exp_dna_helical_axis": (
            dssr_tr[:, [12, 13, 14, 15, 16, 17, 30, 31, 32, 33, 34, 35, 48, 49, 50, 51, 52, 53]],
            dssr_bm[:, [12, 13, 14, 15, 16, 17, 30, 31, 32, 33, 34, 35, 48, 49, 50, 51, 52, 53]]
        ),
        # 12. DNA groove deformation & context
        "exp_dna_groove_deform": (
            dssr_tr[:, [54, 55, 56, 57, 58, 59, 60, 61]],
            dssr_bm[:, [54, 55, 56, 57, 58, 59, 60, 61]]
        ),
        # 13. Mechanism: Charge-flip
        "exp_mech_charge_flip": (
            np.concatenate([sampdi_tr[:, [23, 26]], evo_tr[:, [144, 145, 146]]], axis=1),
            np.concatenate([sampdi_bm[:, [23, 26]], evo_bm[:, [144, 145, 146]]], axis=1)
        ),
        # 14. Mechanism: Hydrophobic burial
        "exp_mech_hydro_burial": (
            np.concatenate([sampdi_tr[:, [14, 25, 15]], topo_tr[:, [20, 21]]], axis=1),
            np.concatenate([sampdi_bm[:, [14, 25, 15]], topo_bm[:, [20, 21]]], axis=1)
        ),
        # 15. Mechanism: Aromatic substitution
        "exp_mech_aromatic": (
            np.concatenate([sampdi_tr[:, [9, 10, 11]], evo_tr[:, [137, 135]]], axis=1),
            np.concatenate([sampdi_bm[:, [9, 10, 11]], evo_bm[:, [137, 135]]], axis=1)
        ),
        # 16. Mechanism: Proline / Glycine flexibility
        "exp_mech_pro_gly": (
            np.concatenate([sampdi_tr[:, [27, 28, 16, 17, 18]], topo_tr[:, [22]]], axis=1),
            np.concatenate([sampdi_bm[:, [27, 28, 16, 17, 18]], topo_bm[:, [22]]], axis=1)
        ),
        # 17. Energy flow & graph centrality
        "exp_energy_flow_topo": (
            pnbace_tr[:, [5, 6, 7, 8, 9, 10, 11, 12, 13, 35, 36, 37, 38, 39, 40, 41, 42, 43]],
            pnbace_bm[:, [5, 6, 7, 8, 9, 10, 11, 12, 13, 35, 36, 37, 38, 39, 40, 41, 42, 43]]
        ),
        # 18. Interface energy concentration & budget
        "exp_interface_concentration": (
            np.concatenate([pnbace_tr[:, [4, 19, 34, 44]], evo_tr[:, [140, 150]]], axis=1),
            np.concatenate([pnbace_bm[:, [4, 19, 34, 44]], evo_bm[:, [140, 150]]], axis=1)
        )
    }

    oof_dict = {'mutation_id': df_tr['mutation_id'].values, 'y_true': y_train}
    bm_dict = {'mutation_id': df_bm['mutation_id'].values, 'y_true': y_bench}
    performance_dict = {}

    print(f"Training {len(expert_definitions)} specialized XGBoost experts under 5-fold PDB GroupKFold...")

    for i, (name, (X_t, X_b)) in enumerate(expert_definitions.items()):
        oof_p, bm_p = train_single_expert(X_t, y_train, groups, X_b, name, seed=100 + i * 7)
        oof_dict[name] = oof_p
        bm_dict[name] = bm_p

        m_oof = compute_metrics(y_train, oof_p)
        m_bm = compute_metrics(y_bench, bm_p)

        performance_dict[name] = {
            "dim": int(X_t.shape[1]),
            "oof": {k: float(v) for k, v in m_oof.items()},
            "bench": {k: float(v) for k, v in m_bm.items()}
        }
        print(f"  [{i+1:02d}/18] {name:28s} | OOF R²={m_oof['R2']:.4f}, r={m_oof['r']:.4f} | BM R²={m_bm['R2']:.4f}, r={m_bm['r']:.4f}")

    df_oof = pd.DataFrame(oof_dict)
    df_bm_out = pd.DataFrame(bm_dict)

    df_oof.to_parquet("results/stage14/pnbace_expert_oof_predictions.parquet", index=False)
    df_bm_out.to_parquet("results/stage14/pnbace_expert_bench_predictions.parquet", index=False)

    with open("results/stage14/pnbace_expert_performance.json", 'w') as f:
        json.dump(performance_dict, f, indent=2)

    print("\nSaved 18 expert predictions and performance scorecard.")
    print("=" * 80)


if __name__ == '__main__':
    main()
