"""
Stage 85 - Script 08: Stage-76 Prior Decomposition & Physical Evidence Coupling
Analyzes Stage-76 prior predictions (y_hat_76) alongside physical state transitions (Delta S):
- Agreement Score: Concordance between Stage 76 prediction and net physical energy delta
- Conflict Score: Directional disagreement weighted by physical consistency
- Evidence Score: Independent structural support from relaxed coordinates & graph flux
- Prior Modulated Signal: Prior prediction coupled with observable physical support
Outputs:
  results/stage85/STAGE85_STAGE76_PRIOR_DECOMP.csv
"""
import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=== Stage 85 - Step 08: Stage-76 Prior Decomposition ===")
    os.makedirs("results/stage85", exist_ok=True)
    
    # 1. Load OOF Predictions (Stage 76 prior), Energy Transitions, and Consistency
    df_oof = pd.read_csv("results/stage84/STAGE84_OOF_PREDICTIONS.csv")
    df_energy = pd.read_csv("results/stage85/STAGE85_ENERGY_TRANSITIONS.csv")
    df_cons = pd.read_csv("results/stage85/STAGE85_CONSISTENCY.csv")
    df_conf = pd.read_csv("results/stage85/STAGE85_CONFORMER_STATS.csv")
    
    print(f"  Decomposing Stage 76 prior for {len(df_oof)} mutations...")
    
    records = []
    for i in range(len(df_oof)):
        orow = df_oof.iloc[i]
        erow = df_energy.iloc[i]
        crow = df_cons.iloc[i]
        conf_row = df_conf.iloc[i]
        
        y_76 = float(orow['y_stage76'])
        dE_tot = float(erow['net_energy_sum'])
        e_norm = float(erow['energy_trans_norm'])
        cons = float(crow['physical_transition_consistency'])
        ev_str = float(crow['evidence_strength'])
        conf_rel = float(conf_row['conformer_reliability_factor'])
        
        # 1. Agreement Score: +1.0 for full sign match, 0.0 for neutral, -1.0 for full reversal
        sign_76 = np.sign(y_76)
        sign_E = np.sign(dE_tot)
        if sign_76 == sign_E and sign_76 != 0:
            agreement_score = 1.0
        elif sign_76 == 0 or sign_E == 0:
            agreement_score = 0.5
        else:
            agreement_score = -1.0
            
        # 2. Conflict Score: High when Stage 76 disagrees with strongly supported physical evidence
        if agreement_score < 0:
            conflict_score = float(abs(y_76) * cons * (1.0 - np.exp(-e_norm * 0.5)))
        else:
            conflict_score = 0.0
            
        # 3. Evidence Score: Independent structural evidence density
        evidence_score = float(ev_str * (0.5 + 0.5 * conf_rel))
        
        # 4. Modulated Prior Signal: Dampens Stage 76 when physical conflict is high and evidence is strong
        suppression_factor = float(np.exp(-conflict_score * 0.8))
        s76_evidence_modulated = float(y_76 * suppression_factor)
        
        records.append({
            "split": orow['split'],
            "entry_idx": i,
            "mutation_key": orow['mutation_key'],
            "complex_id": orow['complex_id'],
            "y_stage76": y_76,
            "net_energy_sum": dE_tot,
            "s76_agreement_score": agreement_score,
            "s76_conflict_score": conflict_score,
            "s76_evidence_score": evidence_score,
            "s76_suppression_factor": suppression_factor,
            "s76_evidence_modulated": s76_evidence_modulated
        })
        
    df_out = pd.DataFrame(records)
    out_csv = "results/stage85/STAGE85_STAGE76_PRIOR_DECOMP.csv"
    df_out.to_csv(out_csv, index=False)
    
    print("\n  STAGE 76 PRIOR DECOMPOSITION CENSUS:")
    print(f"    Mutations with High Physical Agreement (Score = 1.0): {np.sum(df_out['s76_agreement_score'] == 1.0)} ({np.sum(df_out['s76_agreement_score'] == 1.0)/len(df_out)*100:.1f}%)")
    print(f"    Mutations with Physical Conflict (Score = -1.0):       {np.sum(df_out['s76_agreement_score'] == -1.0)} ({np.sum(df_out['s76_agreement_score'] == -1.0)/len(df_out)*100:.1f}%)")
    print(f"    Mean Conflict Score: {df_out['s76_conflict_score'].mean():.4f}")
    print(f"    Mean Evidence Score: {df_out['s76_evidence_score'].mean():.4f}")
    
    print(f"\n  Saved {out_csv}")

if __name__ == '__main__':
    main()
