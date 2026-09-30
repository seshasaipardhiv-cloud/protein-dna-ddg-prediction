"""
Stage 74 - Script 05: Pairwise Mutation Contrast Generation & Graph Construction
Constructs within-complex mutation pairs (i, j) for complexes with >= 2 mutations:
  Target: r_ij = (y_i - y_j) - (y_s66_i - y_s66_j) = e_i - e_j
  Features:
    - Mutation differences (charge, volume, hydropathy, etc.)
    - Structural differences (contact density, SASA, H-bonds, electrostatic)
    - Cross-mutation feature distance and geometry
    - Stage66 & expert prediction contrasts
  Sampling: Caps pairs per complex (max 40) to prevent large complexes from dominating.
Outputs:
  results/stage74/STAGE74_PAIRWISE_GRAPH.csv
  results/stage74/stage74_pairs_dev.parquet
  results/stage74/stage74_pairs_bench.parquet
"""
import json
import os
import numpy as np
import pandas as pd

def build_pairs_for_cohort(df_features, y_s66, df_experts, complexes, y_true=None, max_pairs_per_complex=40, seed=42):
    rng = np.random.RandomState(seed)
    N = len(df_features)
    
    exp_cols = [c for c in df_experts.columns if c.startswith('pred_') and c != 'pred_s66']
    exp_preds = df_experts[exp_cols].values
    exp_mean = np.mean(exp_preds, axis=1)
    exp_std = np.std(exp_preds, axis=1)
    
    delta_charge = df_features['delta_charge'].values
    delta_vol = df_features['delta_volume'].values
    delta_hydro = df_features['delta_hydropathy'].values
    contact_density = df_features['contact_density'].values
    total_contacts = df_features['total_contacts'].values
    hb_total = df_features['hb_total'].values
    delta_elec = df_features['delta_elec_energy'].values
    delta_vdw = df_features['delta_vdw_energy'].values
    mut_sasa = df_features['mut_sasa'].values
    
    unique_complexes = np.unique(complexes)
    
    pair_rows = []
    
    for c in unique_complexes:
        idxs = np.where(complexes == c)[0]
        k = len(idxs)
        if k < 2:
            continue
            
        all_possible_pairs = []
        for a_idx in range(k):
            for b_idx in range(a_idx + 1, k):
                all_possible_pairs.append((idxs[a_idx], idxs[b_idx]))
                
        n_pairs = len(all_possible_pairs)
        if n_pairs > max_pairs_per_complex:
            selected_indices = rng.choice(n_pairs, size=max_pairs_per_complex, replace=False)
            selected_pairs = [all_possible_pairs[p] for p in selected_indices]
        else:
            selected_pairs = all_possible_pairs
            
        for i, j in selected_pairs:
            diff_s66 = float(y_s66[i] - y_s66[j])
            diff_chg = float(delta_charge[i] - delta_charge[j])
            diff_vol = float(delta_vol[i] - delta_vol[j])
            diff_hyd = float(delta_hydro[i] - delta_hydro[j])
            diff_dens = float(contact_density[i] - contact_density[j])
            diff_cont = float(total_contacts[i] - total_contacts[j])
            diff_hb = float(hb_total[i] - hb_total[j])
            diff_elec = float(delta_elec[i] - delta_elec[j])
            diff_vdw = float(delta_vdw[i] - delta_vdw[j])
            diff_sasa = float(mut_sasa[i] - mut_sasa[j])
            diff_exp_m = float(exp_mean[i] - exp_mean[j])
            diff_exp_s = float(exp_std[i] - exp_std[j])
            
            feat_dist = float(np.sqrt(diff_chg**2 + (diff_vol/50.0)**2 + diff_hyd**2 + diff_dens**2))
            
            row = {
                "complex_id": c,
                "idx_i": int(i),
                "idx_j": int(j),
                "diff_s66": diff_s66,
                "diff_charge": diff_chg,
                "diff_volume": diff_vol,
                "diff_hydropathy": diff_hyd,
                "diff_contact_density": diff_dens,
                "diff_total_contacts": diff_cont,
                "diff_hb_total": diff_hb,
                "diff_delta_elec": diff_elec,
                "diff_delta_vdw": diff_vdw,
                "diff_mut_sasa": diff_sasa,
                "diff_exp_mean": diff_exp_m,
                "diff_exp_std": diff_exp_s,
                "feat_dist": feat_dist,
                "same_charge_sign": int(np.sign(delta_charge[i]) == np.sign(delta_charge[j])),
                "same_volume_sign": int(np.sign(delta_vol[i]) == np.sign(delta_vol[j]))
            }
            
            if y_true is not None:
                dy_true = float(y_true[i] - y_true[j])
                r_ij = dy_true - diff_s66
                row["delta_y_true"] = dy_true
                row["r_ij"] = r_ij
                row["sign_r_ij"] = 1 if r_ij > 0 else (-1 if r_ij < 0 else 0)
                row["abs_r_ij"] = abs(r_ij)
                
            pair_rows.append(row)
            
    return pd.DataFrame(pair_rows)

def main():
    print("=== Stage 74 - Step 05: Pairwise Mutation Contrast Generation ===")
    os.makedirs("results/stage74", exist_ok=True)
    
    # 1. Development Cohort
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_oof_exp = pd.read_csv("results/stage70/STAGE70_EXPERT_PREDICTIONS_OOF.csv")
    y_true_dev = df_dev['y_true'].values
    y_s66_dev = df_dev['y_stage66'].values
    complexes_dev = df_dev['complex_id'].values
    
    print("  Generating Development pairwise contrasts (with balanced sampling)...")
    df_pairs_dev = build_pairs_for_cohort(
        df_dev, y_s66_dev, df_oof_exp, complexes_dev,
        y_true=y_true_dev, max_pairs_per_complex=40, seed=42
    )
    df_pairs_dev.to_parquet("results/stage74/stage74_pairs_dev.parquet", index=False)
    print(f"    Created {len(df_pairs_dev)} training pairs across {df_pairs_dev['complex_id'].nunique()} complexes.")
    
    # 2. Benchmark Cohort (STRICT ZERO-SHOT: y_true is None)
    df_bench_feat = pd.read_parquet("results/stage42/pda_features_bench.parquet")
    df_s66_bench = pd.read_csv("results/stage66/STAGE66_PREDICTIONS.csv")
    df_bench_exp = pd.read_csv("results/stage70/stage70_expert_predictions_bench.csv")
    y_s66_bench = df_s66_bench['y_stage66'].values
    complexes_bench = df_s66_bench['complex_id'].values
    
    print("  Generating Benchmark pairwise contrasts (strictly unlabeled)...")
    df_pairs_bench = build_pairs_for_cohort(
        df_bench_feat, y_s66_bench, df_bench_exp, complexes_bench,
        y_true=None, max_pairs_per_complex=40, seed=42
    )
    df_pairs_bench.to_parquet("results/stage74/stage74_pairs_bench.parquet", index=False)
    print(f"    Created {len(df_pairs_bench)} benchmark contrast pairs across {df_pairs_bench['complex_id'].nunique()} complexes.")
    
    # 3. Save STAGE74_PAIRWISE_GRAPH.csv summarizing the pairwise graph topology
    graph_summary = df_pairs_bench[[
        "complex_id", "idx_i", "idx_j", "diff_s66", "diff_charge", "diff_volume",
        "diff_hydropathy", "diff_contact_density", "diff_hb_total", "feat_dist"
    ]].copy()
    graph_summary["mutation_i"] = [f"{df_s66_bench.loc[i, 'wild_type']}_{i}_{df_s66_bench.loc[i, 'mutant']}" for i in graph_summary["idx_i"]]
    graph_summary["mutation_j"] = [f"{df_s66_bench.loc[j, 'wild_type']}_{j}_{df_s66_bench.loc[j, 'mutant']}" for j in graph_summary["idx_j"]]
    
    out_csv = "results/stage74/STAGE74_PAIRWISE_GRAPH.csv"
    graph_summary.to_csv(out_csv, index=False)
    print(f"  Saved STAGE74_PAIRWISE_GRAPH.csv ({len(graph_summary)} rows)")

if __name__ == "__main__":
    main()
