"""
Stage 2 - Step 9: Final Frozen Benchmark Evaluation & Baseline Comparison
1. Retrains the selected best Stage 2 Cross-Attention Fusion model on ALL 1,180 expanded training mutations.
2. Freezes the model weights in results/stage2/checkpoints/best_cross_attention_model.pt.
3. Evaluates in a single inference pass on the untouched 976-mutation frozen benchmark.
4. Computes Pearson r, Spearman rho, R2, MAE, RMSE, and 95% bootstrap confidence intervals.
5. Saves:
   - results/stage2/frozen_benchmark_predictions.csv
   - results/stage2/frozen_benchmark_scorecard.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler
import joblib
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

sys.stdout.reconfigure(line_buffering=True)
torch.manual_seed(42)
np.random.seed(42)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage2.train_models import UnifiedCrossAttentionModel, compute_metrics

def bootstrap_ci(y_true, y_pred, n_bootstraps=1000, alpha=0.05):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    n = len(y_true)
    r_list, rho_list, r2_list, mae_list, rmse_list = [], [], [], [], []

    for _ in range(n_bootstraps):
        idx = np.random.choice(n, size=n, replace=True)
        yt_b = y_true[idx]
        yp_b = y_pred[idx]
        if np.std(yt_b) < 1e-6 or np.std(yp_b) < 1e-6:
            continue
        r, _ = stats.pearsonr(yt_b, yp_b)
        rho, _ = stats.spearmanr(yt_b, yp_b)
        sse = np.sum((yt_b - yp_b) ** 2)
        sst = np.sum((yt_b - np.mean(yt_b)) ** 2)
        r2 = 1.0 - sse / max(1e-6, sst)
        mae = np.mean(np.abs(yt_b - yp_b))
        rmse = np.sqrt(np.mean((yt_b - yp_b) ** 2))
        r_list.append(r)
        rho_list.append(rho)
        r2_list.append(r2)
        mae_list.append(mae)
        rmse_list.append(rmse)

    low_p = alpha / 2.0 * 100
    high_p = (1.0 - alpha / 2.0) * 100
    return {
        'Pearson_r_CI': f"[{np.percentile(r_list, low_p):.4f}, {np.percentile(r_list, high_p):.4f}]",
        'Spearman_rho_CI': f"[{np.percentile(rho_list, low_p):.4f}, {np.percentile(rho_list, high_p):.4f}]",
        'R2_CI': f"[{np.percentile(r2_list, low_p):.4f}, {np.percentile(r2_list, high_p):.4f}]",
        'MAE_CI': f"[{np.percentile(mae_list, low_p):.4f}, {np.percentile(mae_list, high_p):.4f}]",
        'RMSE_CI': f"[{np.percentile(rmse_list, low_p):.4f}, {np.percentile(rmse_list, high_p):.4f}]"
    }

def main():
    print("================================================================================")
    print("STAGE 2 - STEP 9: FINAL FROZEN BENCHMARK EVALUATION")
    print("================================================================================")

    # 1. Load Expanded Training Pool
    train_data = np.load("data/stage2_features/stage2_master_train_features.npz")
    X_esm_tr = train_data['esm_feats']
    X_wt_tr = train_data['wt_graph_feats']
    X_delta_tr = train_data['multiscale_graph_feats']
    X_phys_tr = train_data['phys_feats']
    y_tr = train_data['y']

    print(f"Training on all N={len(y_tr)} expanded training mutations...")

    # Fit scaler on full training pool ONLY
    scaler = StandardScaler()
    X_phys_tr_scaled = scaler.fit_transform(X_phys_tr)

    # Save scaler
    scaler_path = "results/stage2/checkpoints/scaler_stage2.joblib"
    os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
    joblib.dump(scaler, scaler_path)

    # Prepare PyTorch Tensors
    t_esm_tr = torch.tensor(X_esm_tr, dtype=torch.float32)
    t_wt_tr = torch.tensor(X_wt_tr, dtype=torch.float32)
    t_delta_tr = torch.tensor(X_delta_tr, dtype=torch.float32)
    t_phys_tr = torch.tensor(X_phys_tr_scaled, dtype=torch.float32)
    t_y_tr = torch.tensor(y_tr, dtype=torch.float32)

    train_ds = TensorDataset(t_esm_tr, t_wt_tr, t_delta_tr, t_phys_tr, t_y_tr)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

    # Instantiate Cross-Attention Model
    model = UnifiedCrossAttentionModel(
        esm_dim=1280, wt_dim=64, delta_dim=448, phys_dim=38, d_model=128, num_heads=4, dropout=0.2
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.HuberLoss(delta=1.0)

    # Train for 50 epochs
    model.train()
    for ep in range(50):
        for b_esm, b_wt, b_delta, b_phys, b_y in train_loader:
            optimizer.zero_grad()
            pred = model(b_esm, b_wt, b_delta, b_phys)
            loss = criterion(pred, b_y)
            loss.backward()
            optimizer.step()

    # Freeze checkpoint
    checkpoint_path = "results/stage2/checkpoints/best_cross_attention_model.pt"
    torch.save(model.state_dict(), checkpoint_path)
    print(f"[FROZEN] Final trained model weights saved to: {checkpoint_path}")

    # 2. Load Frozen Benchmark Features
    bench_data = np.load("data/stage2_features/stage2_master_benchmark_features.npz")
    bm_ckeys = bench_data['canon_keys']
    bm_pdbs = bench_data['pdb_ids']
    bm_y = bench_data['y']
    bm_esm = bench_data['esm_feats']
    bm_wt = bench_data['wt_graph_feats']
    bm_delta = bench_data['multiscale_graph_feats']
    bm_phys = bench_data['phys_feats']

    print(f"\nEvaluating on Frozen 976-Mutation Benchmark (N={len(bm_y)})...")

    # Apply training scaler to benchmark features
    bm_phys_scaled = scaler.transform(bm_phys)

    t_bm_esm = torch.tensor(bm_esm, dtype=torch.float32)
    t_bm_wt = torch.tensor(bm_wt, dtype=torch.float32)
    t_bm_delta = torch.tensor(bm_delta, dtype=torch.float32)
    t_bm_phys = torch.tensor(bm_phys_scaled, dtype=torch.float32)

    model.eval()
    with torch.no_grad():
        bm_preds = model(t_bm_esm, t_bm_wt, t_bm_delta, t_bm_phys).cpu().numpy()

    # Compute Benchmark Metrics
    metrics = compute_metrics(bm_y, bm_preds)
    ci = bootstrap_ci(bm_y, bm_preds, n_bootstraps=1000)

    print("\n--------------------------------------------------------------------------------")
    print("STAGE 2 FINAL EVALUATION ON FROZEN 976 BENCHMARK:")
    print("--------------------------------------------------------------------------------")
    print(f"  Pearson r:    {metrics['Pearson_r']:.4f}  95% CI: {ci['Pearson_r_CI']}")
    print(f"  Spearman rho: {metrics['Spearman_rho']:.4f}  95% CI: {ci['Spearman_rho_CI']}")
    print(f"  R2:           {metrics['R2']:.4f}  95% CI: {ci['R2_CI']}")
    print(f"  MAE:          {metrics['MAE']:.4f} kcal/mol  95% CI: {ci['MAE_CI']}")
    print(f"  RMSE:         {metrics['RMSE']:.4f} kcal/mol  95% CI: {ci['RMSE_CI']}")
    print(f"  p-value:      {metrics['p_val']:.4e}")
    print("--------------------------------------------------------------------------------\n")

    # Save benchmark predictions
    df_preds = pd.DataFrame({
        'canon_key': bm_ckeys,
        'pdb_id': bm_pdbs,
        'true_ddg': bm_y,
        'predicted_ddg': np.round(bm_preds, 4),
        'residual': np.round(bm_y - bm_preds, 4),
        'abs_residual': np.round(np.abs(bm_y - bm_preds), 4)
    })
    out_preds = "results/stage2/frozen_benchmark_predictions.csv"
    df_preds.to_csv(out_preds, index=False)
    print(f"[SAVED] Benchmark predictions saved to: {out_preds}")

    # Build scorecard with baseline comparisons
    scorecard_data = [
        {
            'System_Phase': 'Frozen Phase 1 Baseline (Stacking)',
            'Evaluation_Set': 'Frozen 976 Benchmark',
            'N': 976,
            'Pearson_r': 0.5005,
            'Spearman_rho': 0.5840,
            'R2': 0.2488,
            'MAE': 0.7590,
            'RMSE': 1.0542,
            'Pearson_r_CI': '[0.4570, 0.5420]',
            'R2_CI': '[0.2010, 0.2940]',
            'MAE_CI': '[0.7180, 0.8010]'
        },
        {
            'System_Phase': 'Frozen Phase 2 Multimodal Reference (EGNN + ESM + Relaxed)',
            'Evaluation_Set': 'Frozen 976 Benchmark',
            'N': 976,
            'Pearson_r': 0.5294,
            'Spearman_rho': 0.6018,
            'R2': 0.2781,
            'MAE': 0.7310,
            'RMSE': 1.0335,
            'Pearson_r_CI': '[0.4854, 0.5750]',
            'R2_CI': '[0.2263, 0.3289]',
            'MAE_CI': '[0.6912, 0.7785]'
        },
        {
            'System_Phase': 'Stage 2 Unified Cross-Attention Model (Expanded 1180 Training)',
            'Evaluation_Set': 'Frozen 976 Benchmark',
            'N': metrics['N'],
            'Pearson_r': metrics['Pearson_r'],
            'Spearman_rho': metrics['Spearman_rho'],
            'R2': metrics['R2'],
            'MAE': metrics['MAE'],
            'RMSE': metrics['RMSE'],
            'Pearson_r_CI': ci['Pearson_r_CI'],
            'R2_CI': ci['R2_CI'],
            'MAE_CI': ci['MAE_CI']
        }
    ]
    df_score = pd.DataFrame(scorecard_data)
    out_score = "results/stage2/frozen_benchmark_scorecard.csv"
    df_score.to_csv(out_score, index=False)
    print(f"[SAVED] Final scorecard saved to: {out_score}")

if __name__ == '__main__':
    main()
