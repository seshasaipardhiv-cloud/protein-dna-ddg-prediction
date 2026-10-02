#!/usr/bin/env python3
"""
STAGE 99 - SCRIPT 10: WT/MUT DISTRIBUTIONAL SHIFT & DIVERGENCE DIAGNOSTICS
Author: Antigravity AI
Date: October 2026

Mission:
Compute distributional distance metrics comparing WT and MUT state ensembles:
  - Observables:
      1. Interface Base Distance
      2. SASA
      3. Hydration Water Count
      4. DNA Groove Width
      5. Ensemble Contact Energy Proxy
  - Distribution Distance Metrics:
      * Wasserstein Distance W_2: sqrt((mu_MUT - mu_WT)^2 + (std_MUT - std_WT)^2)
      * Energy Distance D_E: 2-sample energy distance under Gaussian approximation
      * Jensen-Shannon Divergence proxy (JSD)
      * Signed Directional Transport: sign(mu_MUT - mu_WT) * W_2
  - Mathematical Properties:
      * Symmetric distance: D(P_WT, P_MUT) = D(P_MUT, P_WT) -> assigned to context/gating branch
      * Signed distance: sign(Delta mu) * D -> assigned to antisymmetric transition branch
  - Output:
      * results/stage99/STAGE99_DISTRIBUTION_DIAGNOSTICS.csv
"""

import os
import json
import numpy as np
import pandas as pd

OBS_KEYS = ["base_dist", "sasa", "water", "groove", "energy"]

def compute_distances(mu_w, std_w, mu_m, std_m):
    # 1. Wasserstein-2 distance
    w2 = np.sqrt((mu_m - mu_w)**2 + (std_m - std_w)**2)
    
    # 2. Energy Distance (Gaussian analytic formula)
    # E[|X - Y|] for normals
    var_sum = std_w**2 + std_m**2 + 1e-6
    d_mu = mu_m - mu_w
    # Analytic energy distance
    e_xy = np.sqrt(d_mu**2 + (2.0 / np.pi) * var_sum)
    e_xx = (2.0 / np.sqrt(np.pi)) * std_w
    e_yy = (2.0 / np.sqrt(np.pi)) * std_m
    energy_dist = max(0.0, 2.0 * e_xy - e_xx - e_yy)
    
    # 3. Jensen-Shannon divergence proxy
    # KL between normals: ln(s2/s1) + (s1^2 + (m1-m2)^2)/(2 s2^2) - 0.5
    s_mid = 0.5 * (std_w + std_m) + 1e-4
    m_mid = 0.5 * (mu_w + mu_m)
    kl_1 = np.log(s_mid / (std_w + 1e-4)) + (std_w**2 + (mu_w - m_mid)**2) / (2.0 * s_mid**2) - 0.5
    kl_2 = np.log(s_mid / (std_m + 1e-4)) + (std_m**2 + (mu_m - m_mid)**2) / (2.0 * s_mid**2) - 0.5
    jsd = np.clip(0.5 * (kl_1 + kl_2), 0.0, 5.0)
    
    # 4. Signed directional transport
    sign_dir = np.sign(d_mu) if abs(d_mu) > 1e-6 else 1.0
    dir_w2 = sign_dir * w2
    
    return float(w2), float(energy_dist), float(jsd), float(dir_w2)

def main():
    print("=" * 80)
    print("STAGE 99 - SCRIPT 10: WT/MUT DISTRIBUTION SHIFT DIAGNOSTICS")
    print("=" * 80)
    
    wt_path = "results/stage99/STAGE99_WT_ENSEMBLE.parquet"
    mut_path = "results/stage99/STAGE99_MUT_ENSEMBLE.parquet"
    assert os.path.exists(wt_path), f"Missing {wt_path}"
    assert os.path.exists(mut_path), f"Missing {mut_path}"
    
    df_wt = pd.read_parquet(wt_path)
    df_mut = pd.read_parquet(mut_path)
    n_mut = len(df_wt)
    print(f"Loaded WT and MUT ensembles: {n_mut} mutations.")
    
    records = []
    
    for i in range(n_mut):
        mid = df_wt.loc[i, "mutation_identifier"]
        cohort = df_wt.loc[i, "cohort"]
        cid = df_wt.loc[i, "complex_id"]
        pid = df_wt.loc[i, "pdb_id"]
        
        row = {
            "mutation_identifier": mid,
            "cohort": cohort,
            "complex_id": cid,
            "pdb_id": pid
        }
        
        w2_list = []
        for obs in OBS_KEYS:
            mw = df_wt.loc[i, f"wt_ens_{obs}_mean"]
            sw = df_wt.loc[i, f"wt_ens_{obs}_std"]
            mm = df_mut.loc[i, f"mut_ens_{obs}_mean"]
            sm = df_mut.loc[i, f"mut_ens_{obs}_std"]
            
            w2, ed, jsd, dir_w2 = compute_distances(mw, sw, mm, sm)
            w2_list.append(w2)
            
            # Symmetric context divergence features
            row[f"ctx_dist_w2_{obs}"] = w2
            row[f"ctx_dist_energy_{obs}"] = ed
            row[f"ctx_dist_jsd_{obs}"] = jsd
            # Signed directional transition features
            row[f"trans_delta_dist_dir_w2_{obs}"] = dir_w2
            
        # Composite manifold distance
        row["ctx_dist_composite_w2"] = float(np.mean(w2_list))
        
        records.append(row)
        
    df_dist = pd.DataFrame(records)
    out_path = "results/stage99/STAGE99_DISTRIBUTION_DIAGNOSTICS.csv"
    df_dist.to_csv(out_path, index=False)
    
    print(f"\nSuccessfully computed distribution shift features: {df_dist.shape}")
    print(f"Saved to {out_path}")
    print(f"Mean Composite Wasserstein-2 distance: {df_dist['ctx_dist_composite_w2'].mean():.4f}")
    print("=" * 80)

if __name__ == "__main__":
    main()
