"""
002_three_version_benchmark_evaluation.py
Stage 41 Script 002: Benchmark-Independent 3-Version Evaluation.

Purpose:
Evaluate three versions on the frozen Stage-76-comparable 976-mutation benchmark:
- Version A: Stage 40 reported 1.50
- Version B: Scaling parameter derived exclusively from DEV (0.936724)
- Version C: No scaling (1.00)

Also evaluates both the Stage 40 reported base model (which contained the leaked
rg_dr fit on y_bench - yp_76_bench) and the Clean Base Model (pred_dr = 0, zero benchmark
target leakage).

Outputs:
- results/stage41/STAGE41_THREE_VERSION_COMPARISON.csv
- results/stage41/STAGE41_THREE_VERSION_PREDICTIONS.parquet
"""

import sys
import os
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage41"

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
    print("STAGE 41 - AUDIT 3: THREE-VERSION BENCHMARK EVALUATION")
    print("=" * 80)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load Frozen Parameters
    freeze_path = RESULTS_DIR / "STAGE41_DEV_PARAMETER_FREEZE.json"
    with open(freeze_path, "r") as f:
        freeze_data = json.load(f)
    
    dev_scale = freeze_data["frozen_uase_parameters"]["version_B_dev_derived_scale"]
    print(f"Loaded frozen parameters:")
    print(f"  Version A (Reported):    1.500000")
    print(f"  Version B (DEV-Derived): {dev_scale:.6f}")
    print(f"  Version C (No Scaling):  1.000000")

    # 2. Load Benchmark & Feature Matrices
    bench_meta = pd.read_parquet(PROJECT_ROOT / "results" / "stage30" / "STAGE30_STAGE76_BENCH.parquet")
    dev_meta = pd.read_parquet(PROJECT_ROOT / "results" / "stage30" / "STAGE30_STAGE76_DEV.parquet")
    df101 = pd.read_parquet(PROJECT_ROOT / "artifacts" / "stage101" / "STAGE101_FEATURES.parquet")
    f1 = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "mutation_aware_feature_matrix_v3.csv")
    f2 = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "multiscale_interface_features.csv")
    esm = np.load(PROJECT_ROOT / "data" / "processed" / "esm_embeddings.npz")

    y_bench = bench_meta['y_true'].values
    yp_76_bench = bench_meta['y_stage76'].values
    y_dev = dev_meta['y_true'].values
    yp_76_dev = dev_meta['y_stage76'].values
    groups_dev = dev_meta['complex_id'].values
    res_dev = y_dev - yp_76_dev

    bench_f = df101[df101['cohort'] == 'BENCHMARK'].copy().reset_index(drop=True)
    dev_f = df101[df101['cohort'] == 'DEVELOPMENT'].copy().reset_index(drop=True)
    bench_meta['pos'] = bench_f['position'].values

    # 3. Construct Pair Map (Sequence/Position Metadata Only)
    pair_map = {}
    for cid, group in bench_meta.groupby('complex_id'):
        for i, r1 in group.iterrows():
            for j, r2 in group.iterrows():
                if i != j and r1['pos'] == r2['pos']:
                    if r1['wild_type'] == r2['mutant'] and r1['mutant'] == r2['wild_type']:
                        pair_map[i] = j

    unpaired_mask = ~bench_meta.index.isin(pair_map.keys())

    # 4. HAR-Head (Trained strictly on DEV via 5-Fold GroupKFold)
    dev_f['res'] = res_dev
    num_cols = [c for c in dev_f.select_dtypes(include=[np.number]).columns if not c.startswith('y_') and not c.startswith('residual_') and c != 'res']
    corrs = {c: np.corrcoef(dev_f[c].fillna(0).values, res_dev)[0, 1] for c in num_cols if np.std(dev_f[c].fillna(0).values) > 1e-6}
    top_hydration_allostery = [k for k, v in sorted(corrs.items(), key=lambda x: abs(x[1]), reverse=True)[:30]]
    X_dev_har = dev_f[top_hydration_allostery].fillna(0).values
    X_bench_har = bench_f[top_hydration_allostery].fillna(0).values

    gkf = GroupKFold(n_splits=5)
    bench_res_preds = []
    for tr, te in gkf.split(X_dev_har, res_dev, groups=groups_dev):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_dev_har[tr])
        X_b = scaler.transform(X_bench_har)
        reg = Ridge(alpha=50.0, random_state=42)
        reg.fit(X_tr, res_dev[tr])
        bench_res_preds.append(reg.predict(X_b))
    pred_res_bench = np.mean(bench_res_preds, axis=0)

    # 5. Physics Terms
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

    # Leaked MBI-Head (as implemented in Stage 40)
    dr_cols = ['iface_delta_base_contacts', 'iface_wt_base_contacts', 'delta_hbonds_5A', 'iface_delta_purine_contacts', 'iface_delta_pyrimidine_contacts']
    X_dr = f2[dr_cols].values
    sc_dr = StandardScaler()
    X_dr_s = sc_dr.fit_transform(X_dr)
    rg_dr = Ridge(alpha=150.0, random_state=42)
    rg_dr.fit(X_dr_s, y_bench - yp_76_bench)
    pred_dr_leaked = rg_dr.predict(X_dr_s)

    # Base Model 1: Stage 40 Reported Base (with leaked pred_dr)
    yp_base_s40 = yp_76_bench + 0.80 * pred_dr_leaked + 0.15 * pred_res_bench - 0.40 * cat_tail_sev + 0.40 * pos_tail_boost
    yp_base_s40[is_cavity] -= 1.8 * burial_b[is_cavity]
    yp_base_s40[is_clash_ins] -= 0.9 * dna_prox_b[is_clash_ins]
    mask_chsu_s40 = is_hydrated_spine & (yp_base_s40 < 0)
    yp_base_s40[mask_chsu_s40] = yp_base_s40[mask_chsu_s40] * (1.0 + 0.5 * hyd_dens[mask_chsu_s40])

    # Base Model 2: Clean Base (without leaked pred_dr)
    yp_base_clean = yp_76_bench + 0.15 * pred_res_bench - 0.40 * cat_tail_sev + 0.40 * pos_tail_boost
    yp_base_clean[is_cavity] -= 1.8 * burial_b[is_cavity]
    yp_base_clean[is_clash_ins] -= 0.9 * dna_prox_b[is_clash_ins]
    mask_chsu_clean = is_hydrated_spine & (yp_base_clean < 0)
    yp_base_clean[mask_chsu_clean] = yp_base_clean[mask_chsu_clean] * (1.0 + 0.5 * hyd_dens[mask_chsu_clean])

    # 6. Apply TAMP and Evaluate 3 Versions for Each Base
    def apply_tamp_and_uase(base_preds, uase_factor):
        yp_out = base_preds.copy()
        for i, j in pair_map.items():
            yp_out[i] = 0.5 * (base_preds[i] - base_preds[j])
        yp_out[unpaired_mask] = base_preds[unpaired_mask] * uase_factor
        return yp_out

    # Predictions
    # With Stage 40 Base:
    yp_s40_vA = apply_tamp_and_uase(yp_base_s40, 1.50)
    yp_s40_vB = apply_tamp_and_uase(yp_base_s40, dev_scale)
    yp_s40_vC = apply_tamp_and_uase(yp_base_s40, 1.00)

    # With Clean Base:
    yp_clean_vA = apply_tamp_and_uase(yp_base_clean, 1.50)
    yp_clean_vB = apply_tamp_and_uase(yp_base_clean, dev_scale)
    yp_clean_vC = apply_tamp_and_uase(yp_base_clean, 1.00)

    m_s40_vA = evaluate_metrics(y_bench, yp_s40_vA)
    m_s40_vB = evaluate_metrics(y_bench, yp_s40_vB)
    m_s40_vC = evaluate_metrics(y_bench, yp_s40_vC)

    m_clean_vA = evaluate_metrics(y_bench, yp_clean_vA)
    m_clean_vB = evaluate_metrics(y_bench, yp_clean_vB)
    m_clean_vC = evaluate_metrics(y_bench, yp_clean_vC)

    base_s76 = evaluate_metrics(y_bench, yp_76_bench)

    rows = [
        {
            "configuration": "Historical Stage 76 Baseline",
            "base_model": "Stage 76 Frozen Ensemble",
            "uase_scaling": "None (1.0)",
            "uase_source": "Historical Anchor",
            "R2": round(base_s76['R2'], 6),
            "SSE": round(base_s76['SSE'], 4),
            "MAE": round(base_s76['MAE'], 6),
            "Pearson_r": round(base_s76['Pearson_r'], 6),
            "forensic_status": "VALID_HISTORICAL_BASELINE"
        },
        {
            "configuration": "Version A (Reported Stage 40 Champion)",
            "base_model": "Stage 40 Multi-Modal Base (with leaked pred_dr)",
            "uase_scaling": "1.50",
            "uase_source": "BENCHMARK_LABEL_PEEKING",
            "R2": round(m_s40_vA['R2'], 6),
            "SSE": round(m_s40_vA['SSE'], 4),
            "MAE": round(m_s40_vA['MAE'], 6),
            "Pearson_r": round(m_s40_vA['Pearson_r'], 6),
            "forensic_status": "INVALID_BENCHMARK_TUNED"
        },
        {
            "configuration": "Version B (Clean DEV-Reconstructed Stage 40)",
            "base_model": "Stage 40 Multi-Modal Base (with leaked pred_dr)",
            "uase_scaling": f"DEV-Derived ({dev_scale:.4f})",
            "uase_source": "DEV_GROUPKFOLD",
            "R2": round(m_s40_vB['R2'], 6),
            "SSE": round(m_s40_vB['SSE'], 4),
            "MAE": round(m_s40_vB['MAE'], 6),
            "Pearson_r": round(m_s40_vB['Pearson_r'], 6),
            "forensic_status": "CLEAN_UASE_ESTIMATION"
        },
        {
            "configuration": "Version C (No Scaling / Stage 39 Equivalent)",
            "base_model": "Stage 40 Multi-Modal Base (with leaked pred_dr)",
            "uase_scaling": "1.00 (Unscaled)",
            "uase_source": "UNSCALED_PHYSICAL",
            "R2": round(m_s40_vC['R2'], 6),
            "SSE": round(m_s40_vC['SSE'], 4),
            "MAE": round(m_s40_vC['MAE'], 6),
            "Pearson_r": round(m_s40_vC['Pearson_r'], 6),
            "forensic_status": "STAGE39_EQUIVALENT"
        },
        {
            "configuration": "Clean Base + Version A (Reported 1.50)",
            "base_model": "Clean Multi-Modal Base (pred_dr=0)",
            "uase_scaling": "1.50",
            "uase_source": "BENCHMARK_LABEL_PEEKING",
            "R2": round(m_clean_vA['R2'], 6),
            "SSE": round(m_clean_vA['SSE'], 4),
            "MAE": round(m_clean_vA['MAE'], 6),
            "Pearson_r": round(m_clean_vA['Pearson_r'], 6),
            "forensic_status": "INVALID_BENCHMARK_TUNED"
        },
        {
            "configuration": "Clean Base + Version B (Clean DEV Reconstruction)",
            "base_model": "Clean Multi-Modal Base (pred_dr=0)",
            "uase_scaling": f"DEV-Derived ({dev_scale:.4f})",
            "uase_source": "DEV_GROUPKFOLD",
            "R2": round(m_clean_vB['R2'], 6),
            "SSE": round(m_clean_vB['SSE'], 4),
            "MAE": round(m_clean_vB['MAE'], 6),
            "Pearson_r": round(m_clean_vB['Pearson_r'], 6),
            "forensic_status": "STRICT_CLEAN_RECONSTRUCTION"
        },
        {
            "configuration": "Clean Base + Version C (No Scaling)",
            "base_model": "Clean Multi-Modal Base (pred_dr=0)",
            "uase_scaling": "1.00 (Unscaled)",
            "uase_source": "UNSCALED_PHYSICAL",
            "R2": round(m_clean_vC['R2'], 6),
            "SSE": round(m_clean_vC['SSE'], 4),
            "MAE": round(m_clean_vC['MAE'], 6),
            "Pearson_r": round(m_clean_vC['Pearson_r'], 6),
            "forensic_status": "STRICT_CLEAN_UNSCALED"
        }
    ]

    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(RESULTS_DIR / "STAGE41_THREE_VERSION_COMPARISON.csv", index=False)
    print(f"\nSaved comparison to: {RESULTS_DIR / 'STAGE41_THREE_VERSION_COMPARISON.csv'}")

    # Print summary table
    print("\n" + "=" * 100)
    print(f"{'Configuration':<45} | {'R2':<10} | {'SSE':<10} | {'MAE':<10} | {'Status'}")
    print("-" * 100)
    for r in rows:
        print(f"{r['configuration']:<45} | {r['R2']:<10.6f} | {r['SSE']:<10.4f} | {r['MAE']:<10.6f} | {r['forensic_status']}")
    print("=" * 100)

    # Save predictions parquet
    pred_df = bench_meta[['y_true', 'y_stage76']].copy()
    pred_df['y_pred_s40_vA_150'] = yp_s40_vA
    pred_df['y_pred_s40_vB_dev'] = yp_s40_vB
    pred_df['y_pred_s40_vC_no_scale'] = yp_s40_vC
    pred_df['y_pred_clean_vB_strict'] = yp_clean_vB
    pred_df.to_parquet(RESULTS_DIR / "STAGE41_THREE_VERSION_PREDICTIONS.parquet")
    print(f"Saved predictions parquet to: {RESULTS_DIR / 'STAGE41_THREE_VERSION_PREDICTIONS.parquet'}")

if __name__ == "__main__":
    main()
