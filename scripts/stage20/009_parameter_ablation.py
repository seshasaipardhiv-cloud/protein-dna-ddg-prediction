"""
009_parameter_ablation.py
Stage 20 Script 009: Parameter-Scale Ablation (Small-A, Small-B, Small-C)

Compares model capacity vs generalization under fixed experimental sample size (N=303):
- ViT-Small-A: 128 embed, 4 heads, 4 blocks (~595k params, ~1,962 params/obs)
- ViT-Small-B: 192 embed, 6 heads, 6 blocks (~1.91M params, ~6,303 params/obs)
- ViT-Small-C: 256 embed, 8 heads, 6 blocks (~3.37M params, ~11,135 params/obs)

Evaluated under:
1. WT-Complex Grouped CV
2. Family-Grouped CV

Outputs:
- results/stage20/STAGE20_PARAMETER_ABLATION.csv
"""

import sys
import pickle
import importlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path.cwd() / "scripts" / "stage20"))
vit_models = importlib.import_module("004_vit_models")
vit_train = importlib.import_module("005_vit_training")

def compute_metrics(y_true, y_pred):
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    yt = y_true[mask]
    yp = y_pred[mask]
    if len(yt) < 3:
        return {'mae': np.nan, 'rmse': np.nan, 'r2': np.nan, 'pearson_r': np.nan, 'spearman_rho': np.nan}
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    r2 = float(r2_score(yt, yp)) if np.var(yt) > 1e-8 else 0.0
    pr, _ = pearsonr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)
    sr, _ = spearmanr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)
    return {'mae': round(mae, 4), 'rmse': round(rmse, 4), 'r2': round(r2, 4), 'pearson_r': round(float(pr), 4), 'spearman_rho': round(float(sr), 4)}

def main():
    print("=" * 80)
    print("STAGE 20 - SCRIPT 009: PARAMETER-SCALE ABLATION (A vs B vs C)")
    print("=" * 80)

    tokens_pkl = Path("data/structural/stage20_structural_tokens.pkl")
    with open(tokens_pkl, "rb") as f:
        token_data = pickle.load(f)
    dev_records = token_data['dev']

    wt_pdbs = [r['WT_PDB'] for r in dev_records]
    families = [r['protein_family'] for r in dev_records]
    y_deform = np.array([r['TARGET_internal_deformation_8A'] for r in dev_records])

    scales = ['Small-A', 'Small-B', 'Small-C']
    schemes = [
        ('WT_Complex_CV', wt_pdbs),
        ('Family_Grouped_CV', families)
    ]

    param_results = []

    for sc in scales:
        dummy_m = vit_models.build_vit_model(scale=sc, pos_type='P2', model_config='V3')
        n_params = dummy_m.count_parameters()
        ratio = n_params / float(len(dev_records))
        print(f"\nEvaluating ViT-{sc}: {n_params:,} parameters ({ratio:.1f} params/obs)...")

        for cv_name, group_vals in schemes:
            gkf = GroupKFold(n_splits=5)
            splits = list(gkf.split(dev_records, groups=group_vals))
            oof_preds = np.zeros(len(dev_records))

            for fold_idx, (train_idx, val_idx) in enumerate(splits):
                train_recs = [dev_records[i] for i in train_idx]
                val_recs = [dev_records[i] for i in val_idx]

                m_vit = vit_models.build_vit_model(scale=sc, pos_type='P2', model_config='V3')
                res = vit_train.train_vit_pipeline(
                    train_records=train_recs,
                    val_records=val_recs,
                    model=m_vit,
                    model_config='V3',
                    radius=8.0,
                    epochs=20,
                    batch_size=32,
                    lr=3e-4,
                    weight_decay=1e-4,
                    patience=6,
                    seed=42 + fold_idx * 17
                )
                oof_preds[val_idx] = res['predictions']['pred_deform']

            mets = compute_metrics(y_deform, oof_preds)
            row = {
                'scale': sc,
                'embed_dim': dummy_m.embed_dim,
                'n_heads': dummy_m.n_heads,
                'n_blocks': dummy_m.n_blocks,
                'trainable_parameters': n_params,
                'params_per_observation': round(ratio, 1),
                'evaluation_scheme': cv_name,
                'MAE': mets['mae'],
                'RMSE': mets['rmse'],
                'R2': mets['r2'],
                'Pearson_r': mets['pearson_r'],
                'Spearman_rho': mets['spearman_rho']
            }
            param_results.append(row)
            print(f"  {cv_name:18s} | MAE={row['MAE']:.4f} | R2={row['R2']:+.4f} | Pearson={row['Pearson_r']:+.4f}")

    df_param = pd.DataFrame(param_results)
    out_csv = Path("results/stage20/STAGE20_PARAMETER_ABLATION.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_param.to_csv(out_csv, index=False)
    print(f"\n[SAVED] Parameter ablation results written to {out_csv}")
    print(df_param[['scale', 'trainable_parameters', 'params_per_observation', 'evaluation_scheme', 'MAE', 'R2', 'Pearson_r']].to_string(index=False))

if __name__ == '__main__':
    main()
