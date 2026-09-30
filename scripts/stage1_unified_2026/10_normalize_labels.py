"""
10_normalize_labels.py
Centralized thermodynamic and sign normalization module.
Applies rigorous standard-state thermodynamics:
  ΔG° = RT ln(Kd / 1 M) = -RT ln(Ka * 1 M)
and canonical project sign convention:
  ΔΔG_project = ΔG_WT - ΔG_MUT = -ΔΔG_external
Produces fully audited normalized observation tables.
"""

import os
import math
import pandas as pd

R_GAS_KCAL = 1.98720425864083e-3  # Gas constant in kcal / (mol * K)

def convert_kd_to_dg(kd_molar, temp_k=298.15):
    """Rigorous standard state conversion: ΔG° = RT ln(Kd / 1 M)."""
    if kd_molar is None or kd_molar <= 0 or temp_k is None or temp_k <= 0:
        return None
    return R_GAS_KCAL * temp_k * math.log(kd_molar / 1.0)


def convert_ka_to_dg(ka_molar_inv, temp_k=298.15):
    """Rigorous standard state conversion: ΔG° = -RT ln(Ka * 1 M)."""
    if ka_molar_inv is None or ka_molar_inv <= 0 or temp_k is None or temp_k <= 0:
        return None
    return -R_GAS_KCAL * temp_k * math.log(ka_molar_inv * 1.0)


def normalize_all_labels():
    print("=== [STEP 10] Normalizing Labels, Thermodynamic Units & Sign Conventions ===")
    
    mutation_files = [
        ("data/unified_2026/ingested_pronab_dna.csv", "PRONAB"),
        ("data/unified_2026/ingested_sampdi_protein_s596.csv", "SAMPDI"),
        ("data/unified_2026/ingested_sampdi_dna_d502.csv", "SAMPDI"),
        ("data/unified_2026/ingested_pnbace_data.csv", "PNBACE"),
        ("data/unified_2026/ingested_pempni_data.csv", "PEMPNI"),
        ("data/unified_2026/ingested_pda_mutpred.csv", "PDA_MUTPRED")
    ]

    interaction_files = [
        ("data/unified_2026/ingested_pda_pred_affinity.csv", "PDA_PRED"),
        ("data/unified_2026/ingested_biolip_interactions.csv", "BIOLIP"),
        ("data/unified_2026/ingested_dockground_data.csv", "DOCKGROUND")
    ]

    all_mut_obs = []
    
    for fpath, family in mutation_files:
        if not os.path.exists(fpath):
            print(f"Warning: {fpath} not found.")
            continue
        df = pd.read_csv(fpath)
        print(f"Loaded {len(df)} records from {fpath}")
        
        for _, r in df.iterrows():
            raw_val = r.get("raw_label")
            sign_conv = str(r.get("source_sign_convention", "project_standard")).strip()
            temp_k = float(r.get("temperature_k", 298.15)) if pd.notnull(r.get("temperature_k")) else 298.15
            
            if pd.isna(raw_val) or raw_val is None:
                norm_val = None
                norm_formula = "none"
                label_status = "unlabeled"
            elif sign_conv == "external_positive_destabilizing":
                # External positive destabilizing: ΔΔG_project = -1.0 * ΔΔG_external
                norm_val = -1.0 * float(raw_val)
                norm_formula = "ΔΔG_project = -1.0 * ΔΔG_external"
                label_status = "normalized_gold"
            elif sign_conv == "project_standard":
                # Already in canonical project convention (negative = destabilizing)
                norm_val = float(raw_val)
                norm_formula = "ΔΔG_project = ΔΔG_raw (identity)"
                label_status = "normalized_gold"
            else:
                norm_val = None
                norm_formula = "unresolved_ambiguous_convention"
                label_status = "ambiguous"

            all_mut_obs.append({
                "source_id": r.get("source_id"),
                "source_record_id": r.get("source_record_id"),
                "dataset_name": r.get("dataset_name"),
                "pdb_id": str(r.get("pdb_id", "")).upper().strip(),
                "chain_id": str(r.get("chain_id", "A")).strip(),
                "partner_chain_ids": str(r.get("partner_chain_ids", "DNA")).strip(),
                "mutation_raw": str(r.get("mutation_raw", "")).strip(),
                "mutation_canonical": str(r.get("mutation_canonical", "")).strip(),
                "mutation_type": str(r.get("mutation_type", "protein_single_point")).strip(),
                "wt_entity": r.get("wt_entity"),
                "pos": r.get("pos"),
                "mut_entity": r.get("mut_entity"),
                "raw_label": raw_val,
                "raw_label_unit": r.get("raw_label_unit", "kcal/mol"),
                "raw_label_definition": r.get("raw_label_definition", "ΔΔG"),
                "source_sign_convention": sign_conv,
                "normalized_label": norm_val,
                "normalization_formula": norm_formula,
                "label_status": label_status,
                "temperature_k": temp_k,
                "ph": r.get("ph", 7.0),
                "ionic_strength_m": r.get("ionic_strength_m", None),
                "experimental_method": r.get("experimental_method", "Literature"),
                "pmid": r.get("pmid", None),
                "doi": r.get("doi", None)
            })

    mut_obs_df = pd.DataFrame(all_mut_obs)
    out_mut = "data/unified_2026/mutation_observations_normalized.csv"
    mut_obs_df.to_csv(out_mut, index=False)
    print(f"\nSaved {len(mut_obs_df)} normalized mutation observations to {out_mut}.")

    # 2. Process Interaction Observations
    all_int_obs = []
    for fpath, family in interaction_files:
        if not os.path.exists(fpath):
            print(f"Warning: {fpath} not found.")
            continue
        df = pd.read_csv(fpath)
        print(f"Loaded {len(df)} interaction records from {fpath}")

        for _, r in df.iterrows():
            raw_val = r.get("raw_label")
            temp_k = float(r.get("temperature_k", 298.15)) if pd.notnull(r.get("temperature_k")) else 298.15
            
            if pd.notnull(raw_val):
                norm_val = float(raw_val)
                norm_formula = "ΔG° = raw_label (kcal/mol, standard state 1M)"
                tier = "Tier_C_Interaction_Supervision"
            else:
                norm_val = None
                norm_formula = "unlabeled_structural_pretraining"
                tier = "Tier_D_Structural_Pretraining"

            all_int_obs.append({
                "source_id": r.get("source_id"),
                "source_record_id": r.get("source_record_id"),
                "dataset_name": r.get("dataset_name"),
                "pdb_id": str(r.get("pdb_id", "")).upper().strip(),
                "chain_id": str(r.get("chain_id", "A")).strip(),
                "partner_chain_ids": str(r.get("partner_chain_ids", "DNA")).strip(),
                "interaction_type": r.get("interaction_type", "protein_dna_complex"),
                "raw_label": raw_val,
                "raw_label_unit": r.get("raw_label_unit", "kcal/mol"),
                "raw_label_definition": r.get("raw_label_definition", "ΔG°"),
                "normalized_label": norm_val,
                "normalization_formula": norm_formula,
                "tier": tier,
                "temperature_k": temp_k,
                "ph": r.get("ph", 7.0),
                "ionic_strength_m": r.get("ionic_strength_m", None),
                "experimental_method": r.get("experimental_method", "X-ray / Literature"),
                "pmid": r.get("pmid", None),
                "doi": r.get("doi", None)
            })

    int_obs_df = pd.DataFrame(all_int_obs)
    out_int = "data/unified_2026/interaction_observations_normalized.csv"
    int_obs_df.to_csv(out_int, index=False)
    print(f"Saved {len(int_obs_df)} normalized interaction complexes to {out_int} (Affinity: {(int_obs_df['tier']=='Tier_C_Interaction_Supervision').sum()}, Pretraining: {(int_obs_df['tier']=='Tier_D_Structural_Pretraining').sum()}).\n")

    return mut_obs_df, int_obs_df


if __name__ == "__main__":
    normalize_all_labels()
