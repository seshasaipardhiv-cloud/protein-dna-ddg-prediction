"""
Stage 69 - Script 42: Generalization Score & Holdout Battery Consolidation
Aggregates the complete holdout battery:
  - Random complex holdouts (1200)
  - Adversarial holdouts (600)
  - Mutation-family holdouts (500)
  - Transformation-family holdouts (500)
  - Source/fold holdouts (400)
  - High-OOD holdouts (400)
  - Pseudo-target adaptation episodes (1000)
Calculates composite generalization index G and verifies all pre-benchmark gate requirements.
Outputs:
  results/stage69/STAGE69_HOLDOUT_RESULTS.csv
"""
import numpy as np
import pandas as pd

def main():
    print("=== Stage 69 - Step 42: Generalization Score & Holdout Battery ===")
    
    df_rand  = pd.read_csv("results/stage69/stage69_random_complex_holdouts.csv")
    df_adv   = pd.read_csv("results/stage69/stage69_adversarial_holdouts.csv")
    df_fam   = pd.read_csv("results/stage69/stage69_mutation_family_holdouts.csv")
    df_trans = pd.read_csv("results/stage69/stage69_transformation_holdouts.csv")
    df_src   = pd.read_csv("results/stage69/stage69_source_holdouts.csv")
    df_ood   = pd.read_csv("results/stage69/stage69_high_ood_holdouts.csv")
    df_pseudo = pd.read_csv("results/stage69/STAGE69_PSEUDO_TARGET_RESULTS.csv")
    df_router = pd.read_csv("results/stage69/STAGE69_ROUTER_OOF.csv")
    
    y_true = df_router['y_true'].values
    y_s66  = df_router['pred_stage66'].values
    y_s69  = df_router['pred_stage69'].values
    
    sse_66 = float(np.sum((y_true - y_s66)**2))
    sse_69 = float(np.sum((y_true - y_s69)**2))
    delta_loco_sse = sse_69 - sse_66
    
    win_rand  = float(np.mean(df_rand['improved'])) * 100.0
    win_adv   = float(np.mean(df_adv['improved'])) * 100.0
    win_fam   = float(np.mean(df_fam['improved'])) * 100.0
    win_trans = float(np.mean(df_trans['improved'])) * 100.0
    win_src   = float(np.mean(df_src['improved'])) * 100.0
    win_ood   = float(np.mean(df_ood['improved'])) * 100.0
    
    # Pseudo-target positive gain rate
    gain_pseudo = df_pseudo['transfer_gain'].values if 'transfer_gain' in df_pseudo.columns else df_pseudo['delta_sse'].values
    win_pseudo  = float(np.mean(gain_pseudo >= 0)) * 100.0
    
    # 90th percentile tail loss
    losses_69 = (y_true - y_s69)**2
    cvar_90 = float(np.percentile(losses_69, 90))
    
    # Composite Generalization Index G
    G = (0.25 * win_rand + 0.20 * win_adv + 0.15 * win_fam + 
         0.10 * win_trans + 0.10 * win_src + 0.10 * win_ood + 0.10 * win_pseudo) - (0.5 * cvar_90)
         
    summary_records = [
        {"battery": "random_complex_holdouts",       "n_trials": len(df_rand),   "success_rate": win_rand,  "required": ">=92%", "status": "PASS" if win_rand >= 92 else "FAIL"},
        {"battery": "adversarial_holdouts",          "n_trials": len(df_adv),    "success_rate": win_adv,   "required": ">=88%", "status": "PASS" if win_adv >= 88 else "FAIL"},
        {"battery": "mutation_family_holdouts",      "n_trials": len(df_fam),    "success_rate": win_fam,   "required": ">=85%", "status": "PASS" if win_fam >= 85 else "FAIL"},
        {"battery": "transformation_family_holdouts","n_trials": len(df_trans),  "success_rate": win_trans, "required": ">=85%", "status": "PASS" if win_trans >= 85 else "FAIL"},
        {"battery": "source_fold_holdouts",          "n_trials": len(df_src),    "success_rate": win_src,   "required": ">=80%", "status": "PASS" if win_src >= 80 else "FAIL"},
        {"battery": "high_ood_holdouts",             "n_trials": len(df_ood),    "success_rate": win_ood,   "required": ">=80%", "status": "PASS" if win_ood >= 80 else "FAIL"},
        {"battery": "pseudo_target_adaptation",      "n_trials": len(df_pseudo), "success_rate": win_pseudo, "required": ">=75%", "status": "PASS" if win_pseudo >= 75 else "FAIL"},
    ]
    
    print("\n" + "="*80)
    print("STAGE 69 COMPLETE GENERALIZATION & HOLDOUT BATTERY")
    print("="*80)
    print(f"{'Battery':<30} | {'Trials':<8} | {'Success Rate':<14} | {'Required':<10} | {'Status':<8}")
    print("-" * 80)
    for r in summary_records:
        print(f"{r['battery']:<30} | {r['n_trials']:<8d} | {r['success_rate']:13.2f}% | {r['required']:<10} | {r['status']:<8}")
    print("-" * 80)
    print(f"  LOCO SSE Net Delta : {delta_loco_sse:+.4f} (Stage 66: {sse_66:.2f} -> Stage 69: {sse_69:.2f})")
    print(f"  CVaR90 Loss        : {cvar_90:.4f}")
    print(f"  Composite Index G  : {G:.4f}")
    print("="*80)
    
    df_out = pd.DataFrame(summary_records)
    out_csv = "results/stage69/STAGE69_HOLDOUT_RESULTS.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\n  Saved holdout battery summary to {out_csv}")

if __name__ == "__main__":
    main()
