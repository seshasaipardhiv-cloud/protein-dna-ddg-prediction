"""
Stage 74 - Script 03: Transductive Leave-One-Mutation-Out Complex Context
Constructs permutation-invariant unsupervised complex context descriptors for both
development and benchmark cohorts strictly adhering to the LEAVE-ONE-MUTATION-OUT rule:
  For mutation i in complex C, its context vector context_i contains summary statistics
  computed exclusively over S_{C, -i} = {j in C | j != i}.
  No target label (y_true) is ever touched.
Outputs:
  results/stage74/STAGE74_COMPLEX_CONTEXT.csv
  results/stage74/stage74_context_dev.parquet
  results/stage74/stage74_context_bench.parquet
"""
import json
import os
import numpy as np
import pandas as pd

PHYS_COLS = [
    'hb_sidechain_mut', 'delta_charge', 'wt_charge', 'wt_pI', 'sc_donors_wt',
    'delta_pI', 'delta_donors', 'sc_acceptors_wt', 'mut_sasa', 'contacts_CN',
    'contacts_NN', 'contacts_NO', 'contact_bin_3A', 'delta_acceptors',
    'polar_contacts', 'hb_total', 'hb_sidechain_wt', 'contact_density',
    'total_contacts', 'delta_volume', 'delta_hydropathy', 'blosum62_score',
    'delta_vdw_energy', 'delta_elec_energy'
]

def build_lomo_context(df_features, y_s66, df_experts, complexes, dataset_tag="dev"):
    """
    Computes strict leave-one-mutation-out context for each mutation.
    """
    N = len(df_features)
    assert len(y_s66) == N
    assert len(complexes) == N
    
    exp_cols = [c for c in df_experts.columns if c.startswith('pred_') and c != 'pred_s66']
    expert_preds = df_experts[exp_cols].values
    exp_std = np.std(expert_preds, axis=1)
    exp_mean = np.mean(expert_preds, axis=1)
    exp_diff = exp_mean - y_s66
    
    # Pre-extract physical feature vectors
    delta_charge = df_features['delta_charge'].values
    delta_volume = df_features['delta_volume'].values
    delta_hydropathy = df_features['delta_hydropathy'].values
    contact_density = df_features['contact_density'].values
    total_contacts = df_features['total_contacts'].values
    hb_total = df_features['hb_total'].values
    delta_elec = df_features['delta_elec_energy'].values
    delta_vdw = df_features['delta_vdw_energy'].values
    mut_sasa = df_features['mut_sasa'].values
    
    # Global fallbacks for singleton complexes
    global_s66_mean = float(np.mean(y_s66))
    global_s66_std = float(np.std(y_s66))
    global_charge_shift = float(np.mean(np.abs(delta_charge) > 0))
    global_vol_mean = float(np.mean(delta_volume))
    global_hydro_mean = float(np.mean(delta_hydropathy))
    global_density_mean = float(np.mean(contact_density))
    global_contacts_mean = float(np.mean(total_contacts))
    global_hb_mean = float(np.mean(hb_total))
    global_elec_mean = float(np.mean(delta_elec))
    global_vdw_mean = float(np.mean(delta_vdw))
    global_sasa_mean = float(np.mean(mut_sasa))
    global_exp_std = float(np.mean(exp_std))
    global_exp_diff = float(np.mean(exp_diff))
    
    # Output arrays
    ctx_s66_mean = np.zeros(N)
    ctx_s66_std = np.zeros(N)
    ctx_s66_min = np.zeros(N)
    ctx_s66_max = np.zeros(N)
    ctx_s66_range = np.zeros(N)
    ctx_charge_frac = np.zeros(N)
    ctx_vol_mean = np.zeros(N)
    ctx_hydro_mean = np.zeros(N)
    ctx_density_mean = np.zeros(N)
    ctx_contacts_mean = np.zeros(N)
    ctx_hb_mean = np.zeros(N)
    ctx_elec_mean = np.zeros(N)
    ctx_vdw_mean = np.zeros(N)
    ctx_sasa_mean = np.zeros(N)
    ctx_exp_std = np.zeros(N)
    ctx_exp_diff = np.zeros(N)
    ctx_cluster_size = np.zeros(N, dtype=int)
    
    # Group by complex
    unique_complexes = np.unique(complexes)
    complex_indices = {c: np.where(complexes == c)[0] for c in unique_complexes}
    
    for c, idxs in complex_indices.items():
        k = len(idxs)
        if k == 1:
            i = idxs[0]
            ctx_s66_mean[i] = global_s66_mean
            ctx_s66_std[i] = global_s66_std
            ctx_s66_min[i] = global_s66_mean
            ctx_s66_max[i] = global_s66_mean
            ctx_s66_range[i] = 0.0
            ctx_charge_frac[i] = global_charge_shift
            ctx_vol_mean[i] = global_vol_mean
            ctx_hydro_mean[i] = global_hydro_mean
            ctx_density_mean[i] = global_density_mean
            ctx_contacts_mean[i] = global_contacts_mean
            ctx_hb_mean[i] = global_hb_mean
            ctx_elec_mean[i] = global_elec_mean
            ctx_vdw_mean[i] = global_vdw_mean
            ctx_sasa_mean[i] = global_sasa_mean
            ctx_exp_std[i] = global_exp_std
            ctx_exp_diff[i] = global_exp_diff
            ctx_cluster_size[i] = 0
        else:
            for i in idxs:
                # Other mutations in the same complex: STRICT LEAVE-ONE-MUTATION-OUT
                others = idxs[idxs != i]
                assert len(others) == k - 1
                assert i not in others
                
                s66_o = y_s66[others]
                ctx_s66_mean[i] = np.mean(s66_o)
                ctx_s66_std[i] = np.std(s66_o) if len(others) > 1 else 0.0
                ctx_s66_min[i] = np.min(s66_o)
                ctx_s66_max[i] = np.max(s66_o)
                ctx_s66_range[i] = ctx_s66_max[i] - ctx_s66_min[i]
                ctx_charge_frac[i] = np.mean(np.abs(delta_charge[others]) > 0)
                ctx_vol_mean[i] = np.mean(delta_volume[others])
                ctx_hydro_mean[i] = np.mean(delta_hydropathy[others])
                ctx_density_mean[i] = np.mean(contact_density[others])
                ctx_contacts_mean[i] = np.mean(total_contacts[others])
                ctx_hb_mean[i] = np.mean(hb_total[others])
                ctx_elec_mean[i] = np.mean(delta_elec[others])
                ctx_vdw_mean[i] = np.mean(delta_vdw[others])
                ctx_sasa_mean[i] = np.mean(mut_sasa[others])
                ctx_exp_std[i] = np.mean(exp_std[others])
                ctx_exp_diff[i] = np.mean(exp_diff[others])
                ctx_cluster_size[i] = len(others)
                
    df_ctx = pd.DataFrame({
        "complex_id": complexes,
        "ctx_cluster_size": ctx_cluster_size,
        "ctx_s66_mean": ctx_s66_mean,
        "ctx_s66_std": ctx_s66_std,
        "ctx_s66_min": ctx_s66_min,
        "ctx_s66_max": ctx_s66_max,
        "ctx_s66_range": ctx_s66_range,
        "ctx_charge_frac": ctx_charge_frac,
        "ctx_vol_mean": ctx_vol_mean,
        "ctx_hydro_mean": ctx_hydro_mean,
        "ctx_density_mean": ctx_density_mean,
        "ctx_contacts_mean": ctx_contacts_mean,
        "ctx_hb_mean": ctx_hb_mean,
        "ctx_elec_mean": ctx_elec_mean,
        "ctx_vdw_mean": ctx_vdw_mean,
        "ctx_sasa_mean": ctx_sasa_mean,
        "ctx_exp_std": ctx_exp_std,
        "ctx_exp_diff": ctx_exp_diff
    })
    return df_ctx

def main():
    print("=== Stage 74 - Step 03: Transductive Leave-One-Mutation-Out Complex Context ===")
    os.makedirs("results/stage74", exist_ok=True)
    
    # 1. Development Data
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_oof_exp = pd.read_csv("results/stage70/STAGE70_EXPERT_PREDICTIONS_OOF.csv")
    y_s66_dev = df_dev['y_stage66'].values
    complexes_dev = df_dev['complex_id'].values
    
    print(f"  Building Dev leave-one-mutation-out context (N={len(df_dev)} across {len(np.unique(complexes_dev))} complexes)...")
    df_ctx_dev = build_lomo_context(df_dev, y_s66_dev, df_oof_exp, complexes_dev, dataset_tag="dev")
    df_ctx_dev.to_parquet("results/stage74/stage74_context_dev.parquet", index=False)
    
    # 2. Benchmark Data (Unlabeled structural features and Stage66 predictions only)
    df_bench_feat = pd.read_parquet("results/stage42/pda_features_bench.parquet")
    df_s66_bench = pd.read_csv("results/stage66/STAGE66_PREDICTIONS.csv")
    df_bench_exp = pd.read_csv("results/stage70/stage70_expert_predictions_bench.csv")
    y_s66_bench = df_s66_bench['y_stage66'].values
    complexes_bench = df_s66_bench['complex_id'].values
    
    print(f"  Building Benchmark leave-one-mutation-out context (N={len(df_s66_bench)} across {len(np.unique(complexes_bench))} complexes)...")
    df_ctx_bench = build_lomo_context(df_bench_feat, y_s66_bench, df_bench_exp, complexes_bench, dataset_tag="bench")
    df_ctx_bench.to_parquet("results/stage74/stage74_context_bench.parquet", index=False)
    
    # 3. Save STAGE74_COMPLEX_CONTEXT.csv containing benchmark context descriptor summary
    df_bench_out = df_ctx_bench.copy()
    df_bench_out.insert(0, "mutation_id", df_s66_bench['mutation_id'])
    df_bench_out.insert(1, "wild_type", df_s66_bench['wild_type'])
    df_bench_out.insert(2, "mutant", df_s66_bench['mutant'])
    df_bench_out.to_csv("results/stage74/STAGE74_COMPLEX_CONTEXT.csv", index=False)
    
    print(f"  Saved STAGE74_COMPLEX_CONTEXT.csv ({len(df_bench_out)} rows)")
    print(f"  Saved stage74_context_dev.parquet and stage74_context_bench.parquet")

if __name__ == "__main__":
    main()
