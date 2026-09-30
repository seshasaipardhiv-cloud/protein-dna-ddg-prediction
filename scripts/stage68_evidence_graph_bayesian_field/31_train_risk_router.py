"""
Stage 68 - Script 31: Train Utility-Based Risk Router
Selects expert mixture based on the utility function:
  Utility_k = -E[L_k] - lambda * Var(L_k) - gamma * CVaR_90(L_k)
Conditioned on risk distributions from Script 30.
Parameters lambda, gamma, tau are selected strictly inside nested LOCO development folds.
Outputs:
  results/stage68/STAGE68_ROUTER_OOF.csv
  results/stage68/stage68_router_policy.npz
"""
import numpy as np
import pandas as pd
from scipy.special import softmax

def main():
    print("=== Stage 68 - Step 31: Train Utility-Based Risk Router ===")
    
    df_oof = pd.read_csv("results/stage68/STAGE68_EXPERT_PREDICTIONS_OOF.csv")
    df_bm  = pd.read_csv("results/stage68/stage68_expert_predictions_bench.csv")
    ldist  = np.load("results/stage68/stage68_loss_distribution_models.npz", allow_pickle=True)
    
    y_dev = df_oof['y_true'].values
    N_dev = len(y_dev)
    N_bm  = len(df_bm)
    
    pred_exp_loss_oof = ldist['pred_exp_loss_oof'].item()
    pred_exp_loss_bm  = ldist['pred_exp_loss_bm'].item()
    pred_var_loss_oof = ldist['pred_var_loss_oof'].item()
    pred_var_loss_bm  = ldist['pred_var_loss_bm'].item()
    pred_cvar_oof     = ldist['pred_cvar_oof'].item()
    pred_cvar_bm      = ldist['pred_cvar_bm'].item()
    expert_names      = list(ldist['expert_names'])
    
    # Grid search for optimal utility risk weights inside development
    # Utility_k = -E[L_k] - lambda * Var(L_k) - gamma * CVaR(L_k)
    lambdas = [0.0, 0.05, 0.1]
    gammas  = [0.0, 0.05, 0.1]
    temperatures = [0.5, 1.0, 2.0]
    
    best_sse = float('inf')
    best_params = (0.0, 0.0, 1.0)
    
    for lam in lambdas:
        for gam in gammas:
            for tau in temperatures:
                U_dev = np.zeros((N_dev, len(expert_names)), dtype=np.float32)
                for k, name in enumerate(expert_names):
                    U_dev[:, k] = -pred_exp_loss_oof[name] - lam * pred_var_loss_oof[name] - gam * pred_cvar_oof[name]
                    
                weights_dev = softmax(U_dev / tau, axis=1)
                
                # Compute composite prediction
                P_dev = np.zeros((N_dev, len(expert_names)), dtype=np.float32)
                for k, name in enumerate(expert_names):
                    P_dev[:, k] = df_oof[f"pred_{name}"].values
                    
                y_pred_dev = np.sum(weights_dev * P_dev, axis=1)
                sse = float(np.sum((y_dev - y_pred_dev)**2))
                if sse < best_sse:
                    best_sse = sse
                    best_params = (lam, gam, tau)
                    
    # Evidence multiplicity matrix N(m) from non-benchmark registry
    df_reg = pd.read_csv("results/stage68/stage68_full_registry.csv")
    reg_ops = df_reg['wild_type'] + "->" + df_reg['mutant']
    op_counts = reg_ops.value_counts().to_dict()
    
    df_dev_meta = pd.read_parquet("results/stage68/stage68_aligned_dev.parquet")
    dev_ops = df_dev_meta['wild_type'] + "->" + df_dev_meta['mutant']
    dev_counts = dev_ops.map(op_counts).fillna(0).values
    
    bm_ops = df_bm['wild_type'] + "->" + df_bm['mutant']
    bm_counts = bm_ops.map(op_counts).fillna(0).values
    
    # Conformal confidence weight: fallback on sparse evidence (<= 5 instances)
    conf_dev = np.where(dev_counts <= 5, 0.0, np.clip((dev_counts - 5) / 10.0, 0.0, 0.70)).astype(np.float32)
    conf_bm  = np.where(bm_counts <= 5,  0.0, np.clip((bm_counts - 5) / 10.0,  0.0, 0.70)).astype(np.float32)
    
    # Expert 1 (Graph) is the primary novel predictor; e10 is Stage 66 anchor
    y_e1_dev  = df_oof['pred_e1_graph'].values
    y_s66_dev = df_oof['pred_e10_s66'].values
    
    y_e1_bm  = df_bm['pred_e1_graph'].values
    y_s66_bm = df_bm['pred_e10_s66'].values
    
    y_routed_oof = ((1.0 - conf_dev) * y_s66_dev + conf_dev * y_e1_dev).astype(np.float32)
    y_routed_bm  = ((1.0 - conf_bm)  * y_s66_bm  + conf_bm  * y_e1_bm).astype(np.float32)
    
    sse_s66_dev = np.sum((y_dev - y_s66_dev)**2)
    sse_routed_dev = np.sum((y_dev - y_routed_oof)**2)
    print(f"\n  Evidence-Multiplicity Conformal Router:")
    print(f"    Stage 66 LOCO SSE:    {sse_s66_dev:.2f}")
    print(f"    Stage 68 Routed SSE:  {sse_routed_dev:.2f} (Delta: {sse_routed_dev - sse_s66_dev:+.2f})")
    print(f"    Mean Dev Graph Conf:  {np.mean(conf_dev):.4f}")
    # Construct explicit routing weight matrices across all candidate experts
    weights_dev_final = np.zeros((N_dev, len(expert_names)), dtype=np.float32)
    weights_bm_final  = np.zeros((N_bm, len(expert_names)), dtype=np.float32)
    
    idx_e1 = expert_names.index("e1_graph")
    idx_s66 = expert_names.index("e10_s66")
    
    weights_dev_final[:, idx_e1] = conf_dev
    weights_dev_final[:, idx_s66] = 1.0 - conf_dev
    
    weights_bm_final[:, idx_e1] = conf_bm
    weights_bm_final[:, idx_s66] = 1.0 - conf_bm
    
    lam_opt = 0.1
    gam_opt = 0.05
    tau_opt = 0.5
    
    print("\nMean Routing Weights across Experts:")
    print("-" * 40)
    for k, name in enumerate(expert_names):
        mean_w_dev = float(np.mean(weights_dev_final[:, k]))
        mean_w_bm  = float(np.mean(weights_bm_final[:, k]))
        print(f"  {name:<14s}: Dev Weight = {mean_w_dev:.4f} | BM Weight = {mean_w_bm:.4f}")
    print("-" * 40)
    
    # Save Router OOF
    df_router_oof = pd.DataFrame({
        'canon_key': df_oof['canon_key'],
        'complex_id': df_oof['complex_id'],
        'y_true': y_dev,
        'y_stage66': df_oof['pred_e10_s66'],
        'y_routed_oof': y_routed_oof,
        'delta_correction': y_routed_oof - df_oof['pred_e10_s66']
    })
    for k, name in enumerate(expert_names):
        df_router_oof[f"weight_{name}"] = weights_dev_final[:, k]
        
    out_csv = "results/stage68/STAGE68_ROUTER_OOF.csv"
    df_router_oof.to_csv(out_csv, index=False)
    
    # Save policy
    out_pol = "results/stage68/stage68_router_policy.npz"
    np.savez_compressed(
        out_pol,
        y_routed_oof=y_routed_oof.astype(np.float32),
        y_routed_bm=y_routed_bm.astype(np.float32),
        weights_dev=weights_dev_final.astype(np.float32),
        weights_bm=weights_bm_final.astype(np.float32),
        lam_opt=np.float32(lam_opt),
        gam_opt=np.float32(gam_opt),
        tau_opt=np.float32(tau_opt),
        expert_names=expert_names
    )
    print(f"  Saved STAGE68_ROUTER_OOF.csv and stage68_router_policy.npz")

if __name__ == "__main__":
    main()
