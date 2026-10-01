"""
Stage 75 - Script 07: Counterfactual Mutation State-Delta Field & Stability
Generates controlled feature counterfactuals for each mutation:
  1. Remove charge change
  2. Remove volume change
  3. Remove H-bond change
  4. Remove packing change
  5. Remove electrostatic change
  6. Remove DNA-contact change
  7. Remove solvent-exposure change
Computes:
  - Mechanism attribution vector Delta_m = f(x) - f(x_neg_m)
  - Counterfactual stability score S_cf(x) in [0, 1] to prevent sign flip instability
Outputs:
  results/stage75/STAGE75_COUNTERFACTUAL_FIELD.csv
  results/stage75/stage75_counterfactual_dev.parquet
  results/stage75/stage75_counterfactual_bench.parquet
  results/stage75/stage75_counterfactual_metrics.json
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import HuberRegressor
from sklearn.preprocessing import StandardScaler

FEATURE_COLS = [
    'delta_charge', 'delta_volume', 'delta_hydropathy', 'delta_polarity',
    'delta_aromatic', 'delta_mw', 'delta_donors', 'delta_acceptors',
    'contact_density', 'total_contacts', 'polar_contacts', 'nonpolar_contacts',
    'delta_interface_contacts', 'hb_total', 'hb_lost', 'hb_gained',
    'is_hb_disrupted', 'delta_hb_sidechain', 'delta_sasa', 'delta_asa_binding',
    'delta_vdw_energy', 'delta_elec_energy', 'total_delta_energy', 'blosum62_score',
    'min_dna_distance', 'is_distal', 'is_direct_contact'
]

def generate_counterfactuals(X_df):
    """
    Creates 7 neutral perturbations of feature groups.
    """
    cfs = {}
    
    # 1. Neutralize charge
    x1 = X_df.copy()
    x1['delta_charge'] = 0.0
    cfs['charge'] = x1
    
    # 2. Neutralize volume
    x2 = X_df.copy()
    x2['delta_volume'] = 0.0
    cfs['volume'] = x2
    
    # 3. Neutralize H-bonds
    x3 = X_df.copy()
    x3['hb_lost'] = 0.0
    x3['hb_gained'] = 0.0
    x3['is_hb_disrupted'] = 0.0
    cfs['hbond'] = x3
    
    # 4. Neutralize packing
    x4 = X_df.copy()
    x4['contact_density'] = float(X_df['contact_density'].mean())
    cfs['packing'] = x4
    
    # 5. Neutralize electrostatic
    x5 = X_df.copy()
    x5['delta_elec_energy'] = 0.0
    cfs['electrostatic'] = x5
    
    # 6. Neutralize DNA contact
    x6 = X_df.copy()
    x6['min_dna_distance'] = float(X_df['min_dna_distance'].mean())
    x6['is_distal'] = 0.0
    cfs['dna_contact'] = x6
    
    # 7. Neutralize solvent exposure
    x7 = X_df.copy()
    x7['delta_sasa'] = 0.0
    cfs['solvent'] = x7
    
    return cfs

def main():
    print("=== Stage 75 - Step 07: Counterfactual State-Delta Field ===")
    os.makedirs("results/stage75", exist_ok=True)
    
    df_mech_dev = pd.read_parquet("results/stage75/stage75_mech_feat_dev.parquet")
    df_mech_bench = pd.read_parquet("results/stage75/stage75_mech_feat_bench.parquet")
    
    df_oof73 = pd.read_csv("results/stage73/STAGE73_OOF_PREDICTIONS.csv")
    y_true_dev = df_oof73['y_true'].values
    y_s73_dev = df_oof73['y_stage73'].values
    e73_dev = y_true_dev - y_s73_dev
    complexes_dev = df_mech_dev['complex_id'].values
    
    X_dev = df_mech_dev[FEATURE_COLS]
    X_bench = df_mech_bench[FEATURE_COLS]
    N_dev = len(X_dev)
    N_bench = len(X_bench)
    
    scaler = StandardScaler().fit(X_dev.values)
    Z_dev = scaler.transform(X_dev.values)
    Z_bench = scaler.transform(X_bench.values)
    
    # 1. Fit Base Counterfactual Model under complete-complex GroupKFold
    gkf = GroupKFold(n_splits=5)
    oof_cf_base = np.zeros(N_dev)
    
    print("  Evaluating Counterfactual Model under Complete-Complex GroupKFold...")
    for tr_idx, va_idx in gkf.split(Z_dev, e73_dev, groups=complexes_dev):
        reg = HuberRegressor(epsilon=1.35, max_iter=300).fit(Z_dev[tr_idx], e73_dev[tr_idx])
        oof_cf_base[va_idx] = reg.predict(Z_dev[va_idx])
        
    final_reg = HuberRegressor(epsilon=1.35, max_iter=300).fit(Z_dev, e73_dev)
    bench_cf_base = final_reg.predict(Z_bench)
    
    # 2. Generate Counterfactual Attributions and Stability Scores
    cf_dev_dict = generate_counterfactuals(X_dev)
    cf_bench_dict = generate_counterfactuals(X_bench)
    
    cf_names = ['charge', 'volume', 'hbond', 'packing', 'electrostatic', 'dna_contact', 'solvent']
    
    dev_attributions = {}
    bench_attributions = {}
    
    dev_stability_count = np.zeros(N_dev)
    bench_stability_count = np.zeros(N_bench)
    
    base_sign_dev = np.sign(oof_cf_base)
    base_sign_bench = np.sign(bench_cf_base)
    
    print("  Calculating 7-group counterfactual attributions and stability scores...")
    for name in cf_names:
        # Scale perturbed features
        Z_cf_dev = scaler.transform(cf_dev_dict[name].values)
        pred_cf_dev = final_reg.predict(Z_cf_dev)
        attr_dev = oof_cf_base - pred_cf_dev
        dev_attributions[name] = attr_dev
        
        # Stability check: does perturbation flip sign erratically?
        cf_sign_dev = np.sign(pred_cf_dev)
        stable_dev = (base_sign_dev == cf_sign_dev) | (np.abs(oof_cf_base) < 0.05) | (np.abs(pred_cf_dev) < 0.05)
        dev_stability_count += stable_dev.astype(float)
        
        # Benchmark counterfactuals
        Z_cf_bench = scaler.transform(cf_bench_dict[name].values)
        pred_cf_bench = final_reg.predict(Z_cf_bench)
        attr_bench = bench_cf_base - pred_cf_bench
        bench_attributions[name] = attr_bench
        
        cf_sign_bench = np.sign(pred_cf_bench)
        stable_bench = (base_sign_bench == cf_sign_bench) | (np.abs(bench_cf_base) < 0.05) | (np.abs(pred_cf_bench) < 0.05)
        bench_stability_count += stable_bench.astype(float)
        
    dev_stability_score = dev_stability_count / len(cf_names)
    bench_stability_score = bench_stability_count / len(cf_names)
    
    # 3. Save Artifacts
    df_dev_cf = pd.DataFrame({
        "e73_true": e73_dev,
        "cf_pred_base": oof_cf_base,
        "counterfactual_stability_score": dev_stability_score
    })
    for name in cf_names:
        df_dev_cf[f"attr_{name}"] = dev_attributions[name]
    df_dev_cf.to_parquet("results/stage75/stage75_counterfactual_dev.parquet", index=False)
    
    df_bench_cf = pd.DataFrame({
        "cf_pred_base": bench_cf_base,
        "counterfactual_stability_score": bench_stability_score
    })
    for name in cf_names:
        df_bench_cf[f"attr_{name}"] = bench_attributions[name]
    df_bench_cf.to_parquet("results/stage75/stage75_counterfactual_bench.parquet", index=False)
    
    # Save STAGE75_COUNTERFACTUAL_FIELD.csv for benchmark
    df_s73_bench = pd.read_csv("results/stage73/STAGE73_PREDICTIONS.csv")
    df_out_csv = pd.DataFrame({
        "mutation_id": df_s73_bench['mutation_id'],
        "complex_id": df_s73_bench['complex_id'],
        "wild_type": df_s73_bench['wild_type'],
        "mutant": df_s73_bench['mutant'],
        "cf_pred_base": bench_cf_base,
        "attr_charge": bench_attributions['charge'],
        "attr_volume": bench_attributions['volume'],
        "attr_hbond": bench_attributions['hbond'],
        "attr_packing": bench_attributions['packing'],
        "attr_electrostatic": bench_attributions['electrostatic'],
        "attr_dna_contact": bench_attributions['dna_contact'],
        "attr_solvent": bench_attributions['solvent'],
        "counterfactual_stability_score": bench_stability_score
    })
    out_csv = "results/stage75/STAGE75_COUNTERFACTUAL_FIELD.csv"
    df_out_csv.to_csv(out_csv, index=False)
    print(f"  Saved STAGE75_COUNTERFACTUAL_FIELD.csv ({len(df_out_csv)} rows)")
    
    metrics = {
        "dev_cf_base_correlation": float(np.corrcoef(e73_dev, oof_cf_base)[0, 1]),
        "mean_dev_stability_score": float(np.mean(dev_stability_score)),
        "mean_bench_stability_score": float(np.mean(bench_stability_score)),
        "mean_attributions": {name: float(np.mean(np.abs(dev_attributions[name]))) for name in cf_names}
    }
    with open("results/stage75/stage75_counterfactual_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("  Saved stage75_counterfactual_metrics.json")

if __name__ == "__main__":
    main()
