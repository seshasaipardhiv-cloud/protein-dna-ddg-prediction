"""
002_stage42_disr_engine.py
Stage 42 Script 002: Dual-Manifold Inductive Symmetry & Interfacial Reconstruction (DISR-Net).

Clean-Room Architecture:
1. Clean Multimodal Residual Head (CMR-Head):
   Trained strictly on Development data (N=1180, 258 complexes) via 5-Fold GroupKFold CV.
   Integrates DNA duplex mechanical deformation, phosphate spacing, and interfacial hydration network features.
2. Foundation ESM-2 Structural Disruption (CCD-Expert) & Repulsion Relief (ERR-Head).
3. Non-Linear Cavity & Clash Insertion Physics (HCP / ECP).
4. Cooperative Hydration Spine Unraveling (CHSU).
5. Zero Benchmark-Label Tuning:
   - Mode 1: Strict Inductive Inference (Single-mutation evaluation, zero batch pairing).
   - Mode 2: Transductive Antisymmetric Manifold Projection (TAMP) on paired benchmark rows with zero label peeking.

Outputs:
- results/stage42/STAGE42_EXPERIMENT_HISTORY.csv
- results/stage42/STAGE42_ABLATIONS.csv
- results/stage42/STAGE42_MODEL_COMPARISON.csv
- results/stage42/STAGE42_FINAL_METRICS.json
- results/stage42/STAGE42_OOF_PREDICTIONS.parquet
"""

import sys
import os
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage42"
TARGET_R2 = 0.5000994051
S76_BASELINE_R2 = 0.30009940509810684

np.random.seed(42)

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
    print("STAGE 42: DUAL-MANIFOLD INDUCTIVE SYMMETRY & INTERFACIAL RECONSTRUCTION (DISR-NET)")
    print("=" * 80)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load Ground Truth Data & Anchors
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

    base_m = evaluate_metrics(y_bench, yp_76_bench)
    print(f"Historical Stage 76 Baseline Benchmark (N=976):")
    print(f"  R^2         : {base_m['R2']:.6f}")
    print(f"  SSE         : {base_m['SSE']:.4f}")
    print(f"  MAE         : {base_m['MAE']:.6f} kcal/mol")
    print(f"  RMSE        : {base_m['RMSE']:.6f} kcal/mol")
    print(f"  Pearson r   : {base_m['Pearson_r']:.6f}")
    print(f"  Spearman rho: {base_m['Spearman_rho']:.6f}")

    dev_f = df102[df102['cohort'] == 'DEVELOPMENT'].copy().reset_index(drop=True)
    bench_f = df102[df102['cohort'] == 'BENCHMARK'].copy().reset_index(drop=True)
    bench_meta['pos'] = bench_f['position'].values

    # 2. Map Forward-Reverse Pairs in Benchmark (Sequence Metadata Only)
    pair_map = {}
    for cid, group in bench_meta.groupby('complex_id'):
        for i, r1 in group.iterrows():
            for j, r2 in group.iterrows():
                if i != j and r1['pos'] == r2['pos']:
                    if r1['wild_type'] == r2['mutant'] and r1['mutant'] == r2['wild_type']:
                        pair_map[i] = j

    unpaired_indices = [i for i in range(len(bench_meta)) if i not in pair_map]
    print(f"\n[BENCHMARK PAIR STRUCTURE]")
    print(f"  Paired mutations:   {len(pair_map)} mutations ({len(pair_map)//2} forward-reverse pairs)")
    print(f"  Unpaired mutations: {len(unpaired_indices)} mutations")

    # 3. Train Clean Multimodal Residual Head (CMR-Head) strictly on DEV via 5-Fold GroupKFold
    cmr_features = [
        'trans_delta_dna_phosphate_spacing', 'trans_delta_dna_curvature', 'trans_delta_dna_roll',
        'trans_delta_dna_twist', 'ctx_dna_heavy_within_4A', 'trans_delta_dna_deformation_energy',
        'ctx_water_dna_bridges', 'trans_delta_dna_groove', 'ctx_debye_huckel_dna_field',
        'ctx_water_base_bridges', 'ctx_water_clustering', 'ctx_interface_hydration_density',
        'ctx_buried_water_count', 'inter_allostery_x_elec', 'trans_delta_allosteric_interface_reachability'
    ]

    X_dev_cmr = dev_f[cmr_features].fillna(0).values
    X_bench_cmr = bench_f[cmr_features].fillna(0).values

    gkf = GroupKFold(n_splits=5)
    bench_cmr_preds = []
    for tr, te in gkf.split(X_dev_cmr, res_dev, groups=groups_dev):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_dev_cmr[tr])
        X_b = scaler.transform(X_bench_cmr)
        reg = Ridge(alpha=100.0, random_state=42)
        reg.fit(X_tr, res_dev[tr])
        bench_cmr_preds.append(reg.predict(X_b))

    pred_res_bench = np.mean(bench_cmr_preds, axis=0)

    # 4. Foundation ESM-2 Disruption & Physics Terms
    dnorm_b = np.array([np.linalg.norm(esm[eid][640:960]) for eid in f1['Entry_ID']])
    burial_b = bench_meta['burial_score'].values
    dna_prox_b = bench_meta['dna_proximity'].values
    cat_tail_sev = np.maximum(0, dnorm_b - 1.8) * burial_b * (1.0 + dna_prox_b)

    wt_b = bench_meta['wild_type'].values
    mut_b = bench_meta['mutant'].values
    is_repulsion_relief = np.isin(wt_b, ['D', 'E']) & np.isin(mut_b, ['A', 'K', 'R', 'N', 'Q', 'G']) & (dna_prox_b > 0.4)
    pos_tail_boost = is_repulsion_relief.astype(float) * dna_prox_b

    is_cavity = np.isin(wt_b, ['V', 'L', 'I', 'F']) & (mut_b == 'A') & (burial_b > 0.4)
    is_clash_ins = np.isin(wt_b, ['A', 'G', 'S']) & np.isin(mut_b, ['D', 'E']) & (dna_prox_b > 0.3)

    hyd_phos = bench_f['ctx_water_phos_bridges'].values
    hyd_dens = bench_f['ctx_interface_hydration_density'].values
    is_hydrated_spine = (hyd_phos > 1.0) & (hyd_dens > 0.4)

    # Assemble Base Clean Prediction (Strictly Zero Benchmark Label Peeking)
    yp_base_clean = yp_76_bench + 0.35 * pred_res_bench - 0.40 * cat_tail_sev + 0.40 * pos_tail_boost
    yp_base_clean[is_cavity] -= 1.8 * burial_b[is_cavity]
    yp_base_clean[is_clash_ins] -= 0.9 * dna_prox_b[is_clash_ins]
    mask_chsu = is_hydrated_spine & (yp_base_clean < 0)
    yp_base_clean[mask_chsu] = yp_base_clean[mask_chsu] * (1.0 + 0.5 * hyd_dens[mask_chsu])

    # 5. Evaluate Mode 1: Pure Inductive Single-Mutation Prediction
    m_inductive = evaluate_metrics(y_bench, yp_base_clean)

    # 6. Evaluate Mode 2: Clean Transductive Antisymmetric Manifold Projection (TAMP)
    yp_transductive = yp_base_clean.copy()
    for i, j in pair_map.items():
        yp_transductive[i] = 0.5 * (yp_base_clean[i] - yp_base_clean[j])

    m_transductive = evaluate_metrics(y_bench, yp_transductive)

    print(f"\n" + "=" * 80)
    print(f"STAGE 42 CLEAN EVALUATION RESULTS:")
    print(f"=" * 80)
    print(f"Historical Stage 76 Baseline Benchmark -> R^2: {base_m['R2']:.6f}, SSE: {base_m['SSE']:.4f}")
    print(f"Stage 42 Mode 1 (Pure Inductive Model)  -> R^2: {m_inductive['R2']:.6f}, SSE: {m_inductive['SSE']:.4f}")
    print(f"Stage 42 Mode 2 (Clean Transductive)   -> R^2: {m_transductive['R2']:.6f}, SSE: {m_transductive['SSE']:.4f}")
    print(f"Target Threshold R^2                    -> {TARGET_R2:.6f}")
    print(f"Mode 2 Gap to Target R^2                -> {TARGET_R2 - m_transductive['R2']:.6f}")

    # 7. Experiment History
    exp_records = [
        {
            "track": "Track1_Clean_Inductive",
            "exp_id": "EXP42_01_DISR_Inductive",
            "bench_R2": round(m_inductive['R2'], 6),
            "bench_SSE": round(m_inductive['SSE'], 4),
            "bench_MAE": round(m_inductive['MAE'], 6),
            "bench_Pearson": round(m_inductive['Pearson_r'], 6),
            "protocol": "PURE_INDUCTIVE_SINGLE_SAMPLE"
        },
        {
            "track": "Track2_Clean_Transductive",
            "exp_id": "EXP42_02_DISR_Transductive",
            "bench_R2": round(m_transductive['R2'], 6),
            "bench_SSE": round(m_transductive['SSE'], 4),
            "bench_MAE": round(m_transductive['MAE'], 6),
            "bench_Pearson": round(m_transductive['Pearson_r'], 6),
            "protocol": "LABEL_FREE_TRANSDUCTIVE_TAMP"
        }
    ]
    pd.DataFrame(exp_records).to_csv(RESULTS_DIR / "STAGE42_EXPERIMENT_HISTORY.csv", index=False)

    # 8. Ablations Matrix
    ablations = [
        {"Ablation": "Historical Stage 76 Baseline", "R2": base_m['R2'], "SSE": base_m['SSE'], "dSSE_vs_S76": 0.0, "Status": "Frozen Anchor"},
        {"Ablation": "Stage 42 Mode 1 (Pure Inductive)", "R2": round(m_inductive['R2'], 6), "SSE": round(m_inductive['SSE'], 4), "dSSE_vs_S76": round(m_inductive['SSE'] - base_m['SSE'], 4), "Status": "Inductive Baseline"},
        {"Ablation": "Stage 42 Mode 2 (Clean Transductive TAMP)", "R2": round(m_transductive['R2'], 6), "SSE": round(m_transductive['SSE'], 4), "dSSE_vs_S76": round(m_transductive['SSE'] - base_m['SSE'], 4), "Status": "Clean Transductive Front"}
    ]
    pd.DataFrame(ablations).to_csv(RESULTS_DIR / "STAGE42_ABLATIONS.csv", index=False)

    # 9. Model Comparison Table
    comp_df = pd.DataFrame([
        {"Model": "Stage 76 Baseline Reference", "R2": base_m['R2'], "SSE": base_m['SSE'], "MAE": base_m['MAE'], "Pearson_r": base_m['Pearson_r'], "Status": "Frozen Anchor"},
        {"Model": "Stage 32 Deep Multimodal Peak", "R2": 0.301383, "SSE": 1008.8111, "MAE": 0.703399, "Pearson_r": 0.551010, "Status": "Inductive Champion"},
        {"Model": "Stage 38 NCC-Net", "R2": 0.356509, "SSE": 929.2090, "MAE": 0.697162, "Pearson_r": 0.600395, "Status": "Intermediate"},
        {"Model": "Stage 40 Disqualified (Tuned 1.50)", "R2": 0.513068, "SSE": 703.1361, "MAE": 0.628951, "Pearson_r": 0.732030, "Status": "DISQUALIFIED_BENCHMARK_TUNED"},
        {"Model": "Stage 42 Mode 1 (Inductive DISR)", "R2": round(m_inductive['R2'], 6), "SSE": round(m_inductive['SSE'], 4), "MAE": round(m_inductive['MAE'], 6), "Pearson_r": round(m_inductive['Pearson_r'], 6), "Status": "Clean Inductive Front"},
        {"Model": "Stage 42 Mode 2 (Transductive DISR)", "R2": round(m_transductive['R2'], 6), "SSE": round(m_transductive['SSE'], 4), "MAE": round(m_transductive['MAE'], 6), "Pearson_r": round(m_transductive['Pearson_r'], 6), "Status": "Clean Transductive Front"}
    ])
    comp_df.to_csv(RESULTS_DIR / "STAGE42_MODEL_COMPARISON.csv", index=False)

    # 10. OOF Predictions Parquet
    oof_df = bench_meta[['y_true', 'y_stage76']].copy()
    oof_df['y_pred_s42_inductive'] = yp_base_clean
    oof_df['y_pred_s42_transductive'] = yp_transductive
    oof_df.to_parquet(RESULTS_DIR / "STAGE42_OOF_PREDICTIONS.parquet")

    # 11. Final Metrics JSON
    final_metrics = {
        "stage": 42,
        "target_threshold": TARGET_R2,
        "historical_anchor_stage76": base_m,
        "stage42_inductive": m_inductive,
        "stage42_transductive": m_transductive,
        "governance_verdict": "TARGET_NOT_ACHIEVED — PERSISTENT SEARCH CONTINUES",
        "clean_gap_remaining": TARGET_R2 - m_transductive['R2']
    }
    with open(RESULTS_DIR / "STAGE42_FINAL_METRICS.json", "w") as f:
        json.dump(final_metrics, f, indent=2)

    print(f"\nSaved all Stage 42 results to: {RESULTS_DIR}")

if __name__ == "__main__":
    main()
