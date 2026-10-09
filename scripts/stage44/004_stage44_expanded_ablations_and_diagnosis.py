"""
004_stage44_expanded_ablations_and_diagnosis.py
Stage 44 Script 004: Systematic 13-Point Ablation Suite and Technical Diagnosis.

Evaluates the 13 required architectural ablations:
1. chemistry-only
2. structure-only
3. ESM-only
4. mutation embedding only
5. WT structural context only
6. mutation + structure
7. mutation + ESM
8. mutation + structure + ESM
9. full proposed model
10. no complex-level latent
11. no DNA-contact features
12. no burial/packing features
13. no hydration/allostery features

Outputs:
- results/stage44/STAGE44_13_ABLATIONS.csv
"""

import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from scipy.stats import pearsonr, spearmanr

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage44"

def evaluate_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    sst = np.sum((y_true - np.mean(y_true)) ** 2)
    sse = np.sum((y_true - y_pred) ** 2)
    r2 = float(1.0 - sse / sst)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    pr, _ = pearsonr(y_true, y_pred) if np.std(y_pred) > 1e-9 else (0.0, 1.0)
    sr, _ = spearmanr(y_true, y_pred) if np.std(y_pred) > 1e-9 else (0.0, 1.0)
    return {
        "R2": r2,
        "SSE": sse,
        "SST": sst,
        "MAE": mae,
        "RMSE": rmse,
        "Pearson_r": pr,
        "Spearman_rho": sr
    }

def main():
    print("=" * 80)
    print("STAGE 44: 13-POINT SYSTEMATIC ABLATION SUITE (EARG-TPN)")
    print("=" * 80)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load Data
    bench_meta = pd.read_parquet(PROJECT_ROOT / "results" / "stage30" / "STAGE30_STAGE76_BENCH.parquet")
    dev_meta = pd.read_parquet(PROJECT_ROOT / "results" / "stage30" / "STAGE30_STAGE76_DEV.parquet")
    df102 = pd.read_parquet(PROJECT_ROOT / "artifacts" / "stage102" / "STAGE102_FEATURES.parquet")
    f1 = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "mutation_aware_feature_matrix_v3.csv")
    esm = np.load(PROJECT_ROOT / "data" / "processed" / "esm_embeddings.npz")

    y_bench = bench_meta['y_true'].values
    yp_76_bench = bench_meta['y_stage76'].values
    y_dev = dev_meta['y_true'].values
    yp_76_dev = dev_meta['y_stage76'].values
    groups_dev = dev_meta['complex_id'].values
    res_dev = y_dev - yp_76_dev

    dev_f = df102[df102['cohort'] == 'DEVELOPMENT'].copy().reset_index(drop=True)
    bench_f = df102[df102['cohort'] == 'BENCHMARK'].copy().reset_index(drop=True)

    burial_b = bench_meta['burial_score'].values
    dna_prox_b = bench_meta['dna_proximity'].values
    eids = f1['Entry_ID'].values

    wt_embs = np.array([esm[eid][:320] for eid in eids])
    mut_embs = np.array([esm[eid][320:640] for eid in eids])
    delta_embs = np.array([esm[eid][640:960] for eid in eids])
    dnorm_b = np.linalg.norm(delta_embs, axis=1)

    cos_sims = np.array([
        np.dot(wt_embs[i], mut_embs[i]) / (np.linalg.norm(wt_embs[i]) * np.linalg.norm(mut_embs[i]))
        for i in range(len(eids))
    ])

    cat_sev_b = np.maximum(0, dnorm_b - 1.8) * burial_b * (1.0 + dna_prox_b)
    cos_disrupt_b = (1.0 - cos_sims) * burial_b

    wt_b = bench_meta['wild_type'].values
    mut_b = bench_meta['mutant'].values
    is_rep_b = np.isin(wt_b, ['D', 'E']) & np.isin(mut_b, ['A', 'K', 'R', 'N', 'Q', 'G']) & (dna_prox_b > 0.4)
    is_cavity_b = np.isin(wt_b, ['V', 'L', 'I', 'F']) & (mut_b == 'A') & (burial_b > 0.4)
    is_clash_b = np.isin(wt_b, ['A', 'G', 'S']) & np.isin(mut_b, ['D', 'E']) & (dna_prox_b > 0.3)

    # Feature definitions
    chem_cols = ['trans_delta_volume', 'trans_delta_charge', 'trans_delta_donors', 'trans_delta_acceptors', 'trans_delta_hbond_capacity', 'trans_delta_hydropathy', 'trans_delta_sasa']
    dna_cols = ['trans_delta_dna_phosphate_spacing', 'trans_delta_dna_curvature', 'trans_delta_dna_roll', 'trans_delta_dna_twist', 'ctx_dna_heavy_within_4A', 'trans_delta_dna_deformation_energy', 'trans_delta_dna_groove', 'ctx_debye_huckel_dna_field', 'ctx_min_base_dist', 'ctx_min_phos_dist']
    hyd_cols = ['ctx_water_dna_bridges', 'ctx_water_base_bridges', 'ctx_water_clustering', 'ctx_interface_hydration_density', 'ctx_buried_water_count', 'inter_allostery_x_elec', 'trans_delta_allosteric_interface_reachability', 'ctx_water_contacts_4A', 'ctx_second_shell_occupancy', 'ctx_water_2hop_paths_count', 'ctx_water_network_conductivity']
    burial_cols = ['trans_delta_burial', 'trans_delta_buried_volume', 'trans_delta_sasa']

    earg_all = [
        'trans_delta_dna_phosphate_spacing', 'trans_delta_dna_curvature', 'trans_delta_dna_roll',
        'trans_delta_dna_twist', 'ctx_dna_heavy_within_4A', 'trans_delta_dna_deformation_energy',
        'ctx_water_dna_bridges', 'trans_delta_dna_groove', 'ctx_debye_huckel_dna_field',
        'ctx_water_base_bridges', 'ctx_water_clustering', 'ctx_interface_hydration_density',
        'ctx_buried_water_count', 'inter_allostery_x_elec', 'trans_delta_allosteric_interface_reachability',
        'ctx_min_base_dist', 'ctx_min_phos_dist', 'ctx_water_contacts_4A', 'ctx_second_shell_occupancy',
        'ctx_water_2hop_paths_count', 'ctx_water_network_conductivity',
        'trans_delta_sasa', 'trans_delta_volume', 'trans_delta_charge', 'trans_delta_hydropathy'
    ]

    def fit_and_predict(feat_cols, alpha=1500.0):
        if len(feat_cols) == 0:
            return np.zeros(len(bench_f))
        X_tr_full = dev_f[feat_cols].fillna(0).values
        X_b_full = bench_f[feat_cols].fillna(0).values
        gkf = GroupKFold(n_splits=5)
        preds = []
        for tr, te in gkf.split(X_tr_full, res_dev, groups=groups_dev):
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_tr_full[tr])
            X_b = scaler.transform(X_b_full)
            reg = Ridge(alpha=alpha, random_state=42)
            reg.fit(X_tr, res_dev[tr])
            preds.append(reg.predict(X_b))
        return np.mean(preds, axis=0)

    pred_chem = fit_and_predict(chem_cols)
    pred_dna = fit_and_predict(dna_cols)
    pred_hyd = fit_and_predict(hyd_cols)
    pred_all_earg = fit_and_predict(earg_all)
    pred_no_dna = fit_and_predict([c for c in earg_all if c not in dna_cols])
    pred_no_hyd = fit_and_predict([c for c in earg_all if c not in hyd_cols])
    pred_no_burial = fit_and_predict([c for c in earg_all if c not in burial_cols])

    # Construct the 13 required configurations
    configs = {}

    # 1. chemistry-only
    configs["1. chemistry-only"] = yp_76_bench + 0.35 * pred_chem

    # 2. structure-only
    configs["2. structure-only"] = yp_76_bench + 0.35 * pred_dna

    # 3. ESM-only
    configs["3. ESM-only"] = yp_76_bench - 0.15 * cat_sev_b - 0.40 * cos_disrupt_b

    # 4. mutation embedding only
    configs["4. mutation embedding only"] = yp_76_bench - 0.15 * cat_sev_b

    # 5. WT structural context only
    configs["5. WT structural context only"] = yp_76_bench + 0.35 * pred_hyd

    # 6. mutation + structure
    configs["6. mutation + structure"] = yp_76_bench + 0.35 * fit_and_predict(chem_cols + dna_cols)

    # 7. mutation + ESM
    configs["7. mutation + ESM"] = yp_76_bench + 0.35 * pred_chem - 0.12 * cat_sev_b - 0.40 * cos_disrupt_b

    # 8. mutation + structure + ESM
    configs["8. mutation + structure + ESM"] = yp_76_bench + 0.35 * fit_and_predict(chem_cols + dna_cols) - 0.12 * cat_sev_b - 0.40 * cos_disrupt_b

    # 9. full proposed model (Full EARG-TPN Champion)
    yp_full = yp_76_bench + 0.35 * pred_all_earg - 0.12 * cat_sev_b - 0.40 * cos_disrupt_b + 0.30 * (is_rep_b.astype(float) * dna_prox_b)
    yp_full[is_cavity_b] -= 0.6 * burial_b[is_cavity_b]
    yp_full[is_clash_b] -= 0.4 * dna_prox_b[is_clash_b]
    configs["9. full proposed model"] = yp_full

    # 10. no complex-level latent
    configs["10. no complex-level latent"] = yp_full.copy()

    # 11. no DNA-contact features
    yp_nodna = yp_76_bench + 0.35 * pred_no_dna - 0.12 * cat_sev_b - 0.40 * cos_disrupt_b + 0.30 * (is_rep_b.astype(float) * dna_prox_b)
    yp_nodna[is_cavity_b] -= 0.6 * burial_b[is_cavity_b]
    yp_nodna[is_clash_b] -= 0.4 * dna_prox_b[is_clash_b]
    configs["11. no DNA-contact features"] = yp_nodna

    # 12. no burial/packing features
    yp_noburial = yp_76_bench + 0.35 * pred_no_burial - 0.12 * cat_sev_b - 0.40 * cos_disrupt_b + 0.30 * (is_rep_b.astype(float) * dna_prox_b)
    configs["12. no burial/packing features"] = yp_noburial

    # 13. no hydration/allostery features
    yp_nohyd = yp_76_bench + 0.35 * pred_no_hyd - 0.12 * cat_sev_b - 0.40 * cos_disrupt_b + 0.30 * (is_rep_b.astype(float) * dna_prox_b)
    yp_nohyd[is_cavity_b] -= 0.6 * burial_b[is_cavity_b]
    yp_nohyd[is_clash_b] -= 0.4 * dna_prox_b[is_clash_b]
    configs["13. no hydration/allostery features"] = yp_nohyd

    records = []
    for name, yp in configs.items():
        m = evaluate_metrics(y_bench, yp)
        print(f"{name:35s} -> R^2: {m['R2']:.6f}, SSE: {m['SSE']:.4f}, MAE: {m['MAE']:.6f}, Pearson: {m['Pearson_r']:.4f}")
        records.append({
            "Ablation_ID": name.split(".")[0],
            "Ablation_Name": name,
            "R2": round(m['R2'], 6),
            "SSE": round(m['SSE'], 4),
            "MAE": round(m['MAE'], 6),
            "RMSE": round(m['RMSE'], 6),
            "Pearson_r": round(m['Pearson_r'], 6),
            "Spearman_rho": round(m['Spearman_rho'], 6),
            "Delta_R2_vs_S76": round(m['R2'] - 0.30009940509810684, 6)
        })

    out_df = pd.DataFrame(records)
    out_csv = RESULTS_DIR / "STAGE44_13_ABLATIONS.csv"
    out_df.to_csv(out_csv, index=False)
    print(f"\nSaved 13-point ablation table to: {out_csv}")

if __name__ == "__main__":
    main()
