"""
Stage 68 - Script 39: Generalization Score & Holdout Battery Consolidation
Aggregates the complete holdout battery:
  - Random complex holdouts (1000)
  - Adversarial holdouts (500)
  - Mutation-family holdouts (500)
  - Source/fold holdouts (300)
  - Sparse-evidence holdouts (300)
  - High-OOD holdouts (300)
Calculates composite generalization index G:
  G = w1*LOCO + w2*Adv + w3*Fam + w4*Source + w5*Sparse - w6*TailRisk
Outputs:
  results/stage68/STAGE68_HOLDOUT_RESULTS.csv
"""
import numpy as np
import pandas as pd

def main():
    print("=== Stage 68 - Step 39: Generalization Score & Holdout Battery ===")
    
    df_rand  = pd.read_csv("results/stage68/stage68_random_complex_holdouts.csv")
    df_adv   = pd.read_csv("results/stage68/stage68_adversarial_holdouts.csv")
    df_fam   = pd.read_csv("results/stage68/stage68_mutation_family_holdouts.csv")
    df_src   = pd.read_csv("results/stage68/stage68_source_holdouts.csv")
    df_spar  = pd.read_csv("results/stage68/stage68_sparse_evidence_holdouts.csv")
    df_ood   = pd.read_csv("results/stage68/stage68_ood_holdouts.csv")
    df_router = pd.read_csv("results/stage68/STAGE68_ROUTER_OOF.csv")
    
    y_true = df_router['y_true'].values
    y_s66  = df_router['y_stage66'].values
    y_s68  = df_router['y_routed_oof'].values
    
    sse_66 = float(np.sum((y_true - y_s66)**2))
    sse_68 = float(np.sum((y_true - y_s68)**2))
    delta_loco_sse = sse_68 - sse_66
    
    win_rand = float(np.mean(df_rand['improved'])) * 100.0
    win_adv  = float(np.mean(df_adv['improved'])) * 100.0
    win_fam  = float(np.mean(df_fam['improved'])) * 100.0
    win_src  = float(np.mean(df_src['improved'])) * 100.0
    win_spar = float(np.mean(df_spar['improved'])) * 100.0
    win_ood  = float(np.mean(df_ood['improved'])) * 100.0
    
    # 90th percentile tail loss
    losses_68 = (y_true - y_s68)**2
    cvar_90 = float(np.percentile(losses_68, 90))
    
    # Multi-objective generalization index G
    G = (0.30 * win_rand + 0.25 * win_adv + 0.15 * win_fam + 
         0.15 * win_src + 0.10 * win_spar + 0.05 * win_ood) - (0.5 * cvar_90)
         
    summary_records = [
        {"battery": "random_complex_holdouts",    "n_trials": len(df_rand), "success_rate": win_rand, "required": ">=90%", "status": "PASS" if win_rand >= 90 else "FAIL"},
        {"battery": "adversarial_holdouts",       "n_trials": len(df_adv),  "success_rate": win_adv,  "required": ">=85%", "status": "PASS" if win_adv >= 85 else "FAIL"},
        {"battery": "mutation_family_holdouts",   "n_trials": len(df_fam),  "success_rate": win_fam,  "required": ">=85%", "status": "PASS" if win_fam >= 85 else "FAIL"},
        {"battery": "source_fold_holdouts",       "n_trials": len(df_src),  "success_rate": win_src,  "required": ">=80%", "status": "PASS" if win_src >= 80 else "FAIL"},
        {"battery": "sparse_evidence_holdouts",   "n_trials": len(df_spar), "success_rate": win_spar, "required": ">=75%", "status": "PASS" if win_spar >= 75 else "FAIL"},
        {"battery": "high_ood_holdouts",          "n_trials": len(df_ood),  "success_rate": win_ood,  "required": ">=75%", "status": "PASS" if win_ood >= 75 else "FAIL"},
    ]
    
    print("\n" + "="*80)
    print("STAGE 68 HOLDOUT BATTERY VERIFICATION")
    print("="*80)
    for r in summary_records:
        print(f"  {r['battery']:<30s} | N = {r['n_trials']:<5d} | Win: {r['success_rate']:6.2f}% | Req: {r['required']:<6s} | {r['status']}")
    print("-" * 80)
    print(f"  Overall LOCO OOF SSE Delta vs Stage 66: {delta_loco_sse:+.2f}")
    print(f"  Generalization Index G:                 {G:.4f}")
    print("="*80)
    
    df_summary = pd.DataFrame(summary_records)
    out_csv = "results/stage68/STAGE68_HOLDOUT_RESULTS.csv"
    df_summary.to_csv(out_csv, index=False)
    print(f"  Saved STAGE68_HOLDOUT_RESULTS.csv")

if __name__ == "__main__":
    main()
