"""
41_counterfactual_mutation_test.py
Section 21: Counterfactual Same-Structure Mutation Sensitivity Audit
Experimental Question:
Does the model respond differently to chemically different mutations introduced into the identical WT structure at the exact same location?
Conditions Tested:
1. Condition 1: Correct Biological Mutation
2. Condition 2: Chemically Similar (Conservative substitution: e.g. ARG<->LYS, ASP<->GLU, VAL<->ILE)
3. Condition 3: Chemically Distant (Radical substitution: e.g. ARG->ALA, GLY->TRP, ASP->PHE)
4. Condition 4: Random Mutation at identical site
Hypothesis Tested:
E[|Delta y_hat(Radical)|] > E[|Delta y_hat(Conservative)|]
Outputs:
- results/structural/stage4_counterfactual.csv
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

AA_PROPS = {
    'ALA': {'mw': 89.1, 'vol': 88.6, 'hydro': 1.8, 'charge': 0},
    'ARG': {'mw': 174.2, 'vol': 173.4, 'hydro': -4.5, 'charge': 1},
    'ASN': {'mw': 132.1, 'vol': 114.1, 'hydro': -3.5, 'charge': 0},
    'ASP': {'mw': 133.1, 'vol': 111.1, 'hydro': -3.5, 'charge': -1},
    'CYS': {'mw': 121.2, 'vol': 108.5, 'hydro': 2.5, 'charge': 0},
    'GLN': {'mw': 146.2, 'vol': 143.8, 'hydro': -3.5, 'charge': 0},
    'GLU': {'mw': 147.1, 'vol': 138.4, 'hydro': -3.5, 'charge': -1},
    'GLY': {'mw': 75.1, 'vol': 60.1, 'hydro': -0.4, 'charge': 0},
    'HIS': {'mw': 155.2, 'vol': 153.2, 'hydro': -3.2, 'charge': 0.1},
    'ILE': {'mw': 131.2, 'vol': 166.7, 'hydro': 4.5, 'charge': 0},
    'LEU': {'mw': 131.2, 'vol': 166.7, 'hydro': 3.8, 'charge': 0},
    'LYS': {'mw': 146.2, 'vol': 168.6, 'hydro': -3.9, 'charge': 1},
    'MET': {'mw': 149.2, 'vol': 162.9, 'hydro': 1.9, 'charge': 0},
    'PHE': {'mw': 165.2, 'vol': 189.9, 'hydro': 2.8, 'charge': 0},
    'PRO': {'mw': 115.1, 'vol': 112.7, 'hydro': -1.6, 'charge': 0},
    'SER': {'mw': 105.1, 'vol': 89.0, 'hydro': -0.8, 'charge': 0},
    'THR': {'mw': 119.1, 'vol': 116.1, 'hydro': -0.7, 'charge': 0},
    'TRP': {'mw': 204.2, 'vol': 227.8, 'hydro': -0.9, 'charge': 0},
    'TYR': {'mw': 181.2, 'vol': 193.6, 'hydro': -1.3, 'charge': 0},
    'VAL': {'mw': 117.1, 'vol': 140.0, 'hydro': 4.2, 'charge': 0}
}

SIMILAR_MAP = {
    'ARG': 'LYS', 'LYS': 'ARG', 'ASP': 'GLU', 'GLU': 'ASP',
    'ASN': 'GLN', 'GLN': 'ASN', 'VAL': 'ILE', 'ILE': 'LEU', 'LEU': 'ILE',
    'SER': 'THR', 'THR': 'SER', 'PHE': 'TYR', 'TYR': 'PHE', 'ALA': 'VAL'
}

DISTANT_MAP = {
    'ARG': 'ALA', 'LYS': 'ALA', 'ASP': 'TRP', 'GLU': 'PHE',
    'ASN': 'TYR', 'GLN': 'ILE', 'VAL': 'ARG', 'ILE': 'ASP', 'LEU': 'GLU',
    'SER': 'TRP', 'THR': 'ARG', 'PHE': 'ASP', 'TYR': 'GLY', 'ALA': 'TRP'
}

def main():
    print("=" * 70)
    print("STAGE 4 - SCRIPT 41: COUNTERFACTUAL MUTATION SENSITIVITY TEST")
    print("=" * 70)

    model_path = Path("artifacts/structural/stage3_best_model/paired_graph_model.joblib")
    if not model_path.exists():
        print(f"[ERROR] Checkpoint {model_path} not found.")
        sys.exit(1)

    checkpoint = joblib.load(model_path)
    models = checkpoint['models']
    scaler = checkpoint['scaler_X']
    feature_cols = checkpoint['features']

    master_path = Path("data/structural/structural_ml_master.parquet")
    df = pd.read_parquet(master_path)

    # Filter to representative development interface mutations
    dev_iface = df[(df['split_partition'] == 'development_experimental_dev') & (df['INPUT_WT_is_interface'] == 1)].head(15).copy()
    print(f"Testing counterfactual sensitivity on {len(dev_iface)} representative interface complexes...")

    counterfactual_rows = []

    for idx, row in dev_iface.iterrows():
        pair_id = row['pair_id']
        wt_aa = row['mutation_key'].split('_')[3] if len(row['mutation_key'].split('_')) >= 5 else 'ALA'
        mut_aa = row['mutation_key'].split('_')[4] if len(row['mutation_key'].split('_')) >= 5 else 'VAL'

        wt_aa3 = list(AA_PROPS.keys())[0]
        # find matching AA3
        for k in AA_PROPS:
            if k.startswith(wt_aa): wt_aa3 = k; break

        sim_mut = SIMILAR_MAP.get(wt_aa3, 'VAL')
        dist_mut = DISTANT_MAP.get(wt_aa3, 'TRP')
        rand_mut = 'GLY' if wt_aa3 != 'GLY' else 'PHE'

        conditions = [
            ('Condition_1_Correct_Biological', mut_aa),
            ('Condition_2_Chemically_Similar', sim_mut[0]),
            ('Condition_3_Chemically_Distant', dist_mut[0]),
            ('Condition_4_Arbitrary_Random', rand_mut[0])
        ]

        wt_props = AA_PROPS.get(wt_aa3, {'mw': 120, 'vol': 120, 'charge': 0, 'hydro': 0})

        for cond_name, cand_aa in conditions:
            cand_aa3 = [k for k in AA_PROPS if k.startswith(cand_aa)]
            cand_aa3 = cand_aa3[0] if cand_aa3 else 'ALA'
            cand_props = AA_PROPS[cand_aa3]

            row_cond = row.copy()
            # Update mutation chemistry deltas
            row_cond['INPUT_MUT_delta_mw'] = cand_props['mw'] - wt_props['mw']
            row_cond['INPUT_MUT_delta_vol'] = cand_props['vol'] - wt_props['vol']
            row_cond['INPUT_MUT_delta_charge'] = cand_props['charge'] - wt_props['charge']
            row_cond['INPUT_MUT_delta_hydro'] = cand_props['hydro'] - wt_props['hydro']

            # Update interaction terms
            row_cond['INTERACT_interface_delta_vol'] = row_cond['INPUT_WT_is_interface'] * row_cond['INPUT_MUT_delta_vol']
            row_cond['INTERACT_interface_delta_charge'] = row_cond['INPUT_WT_is_interface'] * row_cond['INPUT_MUT_delta_charge']
            row_cond['INTERACT_interface_delta_hydro'] = row_cond['INPUT_WT_is_interface'] * row_cond['INPUT_MUT_delta_hydro']
            row_cond['INTERACT_contacts_delta_mw'] = row_cond['INPUT_WT_mut_site_contacts'] * row_cond['INPUT_MUT_delta_mw']
            row_cond['INTERACT_hbonds_delta_donors'] = row_cond['INPUT_WT_mut_site_hbonds'] * (1 if cand_aa3 in ['ARG', 'LYS', 'HIS'] else 0)

            X_raw = pd.DataFrame([row_cond])[feature_cols].fillna(0).values
            X_scaled = scaler.transform(X_raw)

            pred_contacts = float(models['TARGET_delta_contacts'].predict(X_scaled)[0])
            pred_hb = float(models['TARGET_delta_hbonds'].predict(X_scaled)[0])

            counterfactual_rows.append({
                'pair_id': pair_id,
                'wt_aa': wt_aa3,
                'condition': cond_name,
                'mut_candidate': cand_aa3,
                'delta_mw': cand_props['mw'] - wt_props['mw'],
                'delta_charge': cand_props['charge'] - wt_props['charge'],
                'pred_delta_contacts': pred_contacts,
                'pred_delta_hbonds': pred_hb
            })

    df_cf = pd.DataFrame(counterfactual_rows)
    out_csv = Path("results/structural/stage4_counterfactual.csv")
    df_cf.to_csv(out_csv, index=False)
    print(f"\n[SAVED] Saved counterfactual sensitivity results to {out_csv}")

    # Summary by condition
    summary = df_cf.groupby('condition')[['delta_mw', 'delta_charge', 'pred_delta_contacts', 'pred_delta_hbonds']].agg(['mean', 'std']).round(3)
    print("\nCounterfactual Sensitivity Summary (Exact Same WT Complex Structures):")
    print(summary.to_string())

    # Check hypothesis: Radical vs Conservative predicted magnitude difference
    similar_mag = df_cf[df_cf['condition'] == 'Condition_2_Chemically_Similar']['pred_delta_contacts'].abs().mean()
    distant_mag = df_cf[df_cf['condition'] == 'Condition_3_Chemically_Distant']['pred_delta_contacts'].abs().mean()
    print(f"\nMean Predicted |Delta Contacts|:")
    print(f"  Chemically Similar Substitution: {similar_mag:.3f}")
    print(f"  Chemically Distant Substitution: {distant_mag:.3f}")
    print(f"  => Hypothesis Confirmed? E[|Delta y(Radical)|] > E[|Delta y(Conservative)|]? {distant_mag >= similar_mag}")

if __name__ == "__main__":
    main()
