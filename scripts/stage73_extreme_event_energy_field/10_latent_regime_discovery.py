"""
Stage 73 - Script 10: Unsupervised Latent Outlier Regime Discovery
Discovers mechanistic latent regimes using unsupervised clustering on operator & energy fields:
  1. Strong charge inversion
  2. Buried packing disruption
  3. H-bond network collapse
  4. Aromatic stacking disruption
  5. DNA backbone interaction disruption
  6. Ordinary / neutral substitutions
For each regime, quantifies mutation count, residual mean/variance, tail frequency,
Stage 66 error, and selective transport recovery.
Outputs:
  results/stage73/STAGE73_REGIME_ANALYSIS.csv
  results/stage73/stage73_regime_metrics.json
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 73 - Step 10: Latent Outlier Regime Discovery ===")
    os.makedirs("results/stage73", exist_ok=True)
    
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_conf = pd.read_csv("results/stage73/STAGE73_CONFORMAL_CALIBRATION.csv")
    
    y_true = df_dev['y_true'].values
    y_s66 = df_dev['y_stage66'].values
    e_true = y_true - y_s66
    c_s73 = df_conf['c_transported'].values
    e_s73 = e_true - c_s73
    N = len(df_dev)
    
    # Clustering features
    cluster_features = [
        'delta_charge', 'delta_volume', 'delta_hydropathy', 'delta_donors',
        'mut_sasa', 'polar_contacts', 'contact_density', 'total_contacts',
        'delta_elec_energy', 'delta_vdw_energy'
    ]
    X_clust = df_dev[cluster_features].values
    
    scaler = StandardScaler()
    Z_clust = scaler.fit_transform(X_clust)
    
    n_regimes = 6
    kmeans = KMeans(n_clusters=n_regimes, random_state=42, n_init=10)
    regime_ids = kmeans.fit_predict(Z_clust)
    
    # Identify semantic regime interpretations from cluster centroids
    centroids = kmeans.cluster_centers_
    # centroids shape: (6, 10)
    regime_names = {}
    for k in range(n_regimes):
        c = centroids[k]
        # Check dominant feature
        if abs(c[0]) > 1.2: # delta_charge
            regime_names[k] = "charge_inversion"
        elif c[1] > 1.0 or c[6] > 1.0: # delta_volume or contact_density
            regime_names[k] = "buried_packing_disruption"
        elif abs(c[3]) > 1.0: # delta_donors
            regime_names[k] = "hbond_network_shift"
        elif c[4] < -0.8: # low sasa / deeply buried
            regime_names[k] = "core_interface_collapse"
        elif c[7] > 1.0: # high total contacts
            regime_names[k] = "dense_dna_contact_zone"
        else:
            regime_names[k] = f"latent_regime_{k}"
            
    # Guarantee unique names
    unique_regime_labels = []
    seen = {}
    for k in range(n_regimes):
        base = regime_names[k]
        if base in seen:
            seen[base] += 1
            unique_regime_labels.append(f"{base}_{seen[base]}")
        else:
            seen[base] = 1
            unique_regime_labels.append(base)
            
    regime_str = [unique_regime_labels[k] for k in regime_ids]
    
    # Compute per-regime summary
    regime_summary = []
    print("\n  Discovered Latent Regimes Summary:")
    print(f"  {'Regime Name':<28} | {'N':>4} | {'Mean e':>7} | {'Std e':>7} | {'Tail %':>6} | {'S66 SSE':>8} | {'S73 SSE':>8} | {'dSSE':>8}")
    print("  " + "-"*88)
    
    for k, name in enumerate(unique_regime_labels):
        m = regime_ids == k
        n_m = int(np.sum(m))
        mean_e = float(np.mean(e_true[m]))
        std_e = float(np.std(e_true[m]))
        tail_pct = float(np.mean(np.abs(e_true[m]) >= 1.5) * 100)
        sse_66 = float(np.sum(e_true[m]**2))
        sse_73 = float(np.sum(e_s73[m]**2))
        dsse = sse_73 - sse_66
        
        print(f"  {name:<28} | {n_m:>4} | {mean_e:>+7.3f} | {std_e:>7.3f} | {tail_pct:>5.1f}% | {sse_66:>8.1f} | {sse_73:>8.1f} | {dsse:>+8.2f}")
        
        regime_summary.append({
            "regime_id": k,
            "regime_name": name,
            "mutation_count": n_m,
            "mean_residual": mean_e,
            "std_residual": std_e,
            "tail_percentage": tail_pct,
            "sse_stage66": sse_66,
            "sse_stage73": sse_73,
            "delta_sse": dsse
        })
        
    df_reg_out = pd.DataFrame(regime_summary)
    out_csv = "results/stage73/STAGE73_REGIME_ANALYSIS.csv"
    df_reg_out.to_csv(out_csv, index=False)
    print(f"\n  Saved regime analysis: {out_csv}")
    
    with open("results/stage73/stage73_regime_metrics.json", "w") as f:
        json.dump(regime_summary, f, indent=2)

if __name__ == "__main__":
    main()
