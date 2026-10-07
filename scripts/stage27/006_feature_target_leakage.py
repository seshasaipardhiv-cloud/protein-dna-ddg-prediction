"""
006_feature_target_leakage.py
Stage 27 Script 006: Adversarial Feature & Target Proxy Audit

Section 9 & 10 Requirements:
- Adversarial audit of every feature used in Stage 26 candidate models:
  * Origin of feature
  * Availability at inference time (WT only vs MUT required)
  * Target dependency
  * Leakage status
  * Biophysical explanation
- Output: results/stage27/STAGE27_FEATURE_LEAKAGE_AUDIT.csv
"""

import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage27"

def main():
    print("=" * 80)
    print("STAGE 27 - SCRIPT 006: ADVERSARIAL FEATURE & INFERENCE-TIME LEAKAGE AUDIT")
    print("=" * 80)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    features_audited = [
        # Chemistry deltas
        {"feature": "INPUT_MUT_delta_mw", "origin": "Amino acid sequence identity change", "allowed_at_inference": True, "target_dependency": False, "leakage_status": "CLEAN", "explanation": "Calculable strictly from WT and mutant amino acid identities"},
        {"feature": "INPUT_MUT_delta_vol", "origin": "Van der Waals volume table", "allowed_at_inference": True, "target_dependency": False, "leakage_status": "CLEAN", "explanation": "Static lookup of amino acid volume differences"},
        {"feature": "INPUT_MUT_delta_hydro", "origin": "Kyte-Doolittle hydrophobicity scale", "allowed_at_inference": True, "target_dependency": False, "leakage_status": "CLEAN", "explanation": "Static lookup of hydrophobicity changes"},
        {"feature": "INPUT_MUT_delta_charge", "origin": "Formal charge at pH 7.0", "allowed_at_inference": True, "target_dependency": False, "leakage_status": "CLEAN", "explanation": "Static lookup of charge shifts"},
        {"feature": "INPUT_MUT_delta_polarity", "origin": "Grantham polarity scale", "allowed_at_inference": True, "target_dependency": False, "leakage_status": "CLEAN", "explanation": "Static lookup of polarity shifts"},
        {"feature": "INPUT_MUT_delta_aromatic", "origin": "Aromatic ring presence delta", "allowed_at_inference": True, "target_dependency": False, "leakage_status": "CLEAN", "explanation": "Binary delta based on PHE/TYR/TRP"},
        {"feature": "INPUT_MUT_delta_h_donors", "origin": "Hydrogen bond donor capacity", "allowed_at_inference": True, "target_dependency": False, "leakage_status": "CLEAN", "explanation": "Static lookup table"},
        {"feature": "INPUT_MUT_delta_h_acceptors", "origin": "Hydrogen bond acceptor capacity", "allowed_at_inference": True, "target_dependency": False, "leakage_status": "CLEAN", "explanation": "Static lookup table"},
        {"feature": "INPUT_MUT_delta_flexibility", "origin": "Vihinen backbone flexibility", "allowed_at_inference": True, "target_dependency": False, "leakage_status": "CLEAN", "explanation": "Static lookup table"},

        # Model structural predictions
        {"feature": "g4_pred_deform", "origin": "Geometry-ViT G4 inference on WT tokens", "allowed_at_inference": True, "target_dependency": False, "leakage_status": "CLEAN", "explanation": "Inferred purely from WT structural tokens and mutation identity"},
        {"feature": "g4_pred_ca", "origin": "Geometry-ViT G4 inference on WT tokens", "allowed_at_inference": True, "target_dependency": False, "leakage_status": "CLEAN", "explanation": "Inferred purely from WT structural tokens and mutation identity"},
        {"feature": "g4_prob_loss", "origin": "Geometry-ViT G4 contact loss head", "allowed_at_inference": True, "target_dependency": False, "leakage_status": "CLEAN", "explanation": "Model-predicted contact perturbation probability"},
        {"feature": "g4_prob_gain", "origin": "Geometry-ViT G4 contact gain head", "allowed_at_inference": True, "target_dependency": False, "leakage_status": "CLEAN", "explanation": "Model-predicted contact perturbation probability"},
        {"feature": "g4_sigma", "origin": "MC-dropout epistemic uncertainty", "allowed_at_inference": True, "target_dependency": False, "leakage_status": "CLEAN", "explanation": "Internal model uncertainty"},
        {"feature": "v0_pred_deform", "origin": "Structure-ViT V0 inference", "allowed_at_inference": True, "target_dependency": False, "leakage_status": "CLEAN", "explanation": "Model prediction from WT tokens"},
        {"feature": "v0_sigma", "origin": "Structure-ViT V0 MC-dropout uncertainty", "allowed_at_inference": True, "target_dependency": False, "leakage_status": "CLEAN", "explanation": "Internal model uncertainty"},
        {"feature": "r3_pred_deform", "origin": "Regime-aware R3 ensemble inference", "allowed_at_inference": True, "target_dependency": False, "leakage_status": "CLEAN", "explanation": "Ensemble prediction from WT tokens"},

        # Physical context features
        {"feature": "INPUT_WT_contacts_total", "origin": "WT crystal structure contact count", "allowed_at_inference": True, "target_dependency": False, "leakage_status": "CLEAN", "explanation": "Derived strictly from WT co-crystal coordinates"},
        {"feature": "INPUT_WT_min_dna_dist", "origin": "WT crystal structure minimum distance to DNA", "allowed_at_inference": True, "target_dependency": False, "leakage_status": "CLEAN", "explanation": "Derived strictly from WT co-crystal coordinates"},
        {"feature": "abs_delta_vol", "origin": "Absolute volume difference", "allowed_at_inference": True, "target_dependency": False, "leakage_status": "CLEAN", "explanation": "Derived from amino acid volume table"},
        {"feature": "abs_delta_charge", "origin": "Absolute charge difference", "allowed_at_inference": True, "target_dependency": False, "leakage_status": "CLEAN", "explanation": "Derived from formal charge lookup"},
        {"feature": "charge_inversion", "origin": "Charge inversion indicator", "allowed_at_inference": True, "target_dependency": False, "leakage_status": "CLEAN", "explanation": "Derived from formal charge lookup"},

        # Experimental Co-crystal Mutant Structural Changes (THE LEAKAGE SOURCE)
        {"feature": "delta_contacts", "origin": "Experimental MUT PDB minus WT PDB contacts", "allowed_at_inference": False, "target_dependency": True, "leakage_status": "FATAL_STRUCTURAL_LEAKAGE", "explanation": "Requires experimentally solved mutant crystal structure; unavailable when predicting mutations in silico"},
        {"feature": "contacts_lost", "origin": "Contacts present in WT PDB but absent in MUT PDB", "allowed_at_inference": False, "target_dependency": True, "leakage_status": "FATAL_STRUCTURAL_LEAKAGE", "explanation": "Requires experimentally solved mutant crystal structure"},
        {"feature": "contacts_gained", "origin": "Contacts absent in WT PDB but present in MUT PDB", "allowed_at_inference": False, "target_dependency": True, "leakage_status": "FATAL_STRUCTURAL_LEAKAGE", "explanation": "Requires experimentally solved mutant crystal structure"},
        {"feature": "delta_hbonds", "origin": "Experimental MUT PDB minus WT PDB H-bonds", "allowed_at_inference": False, "target_dependency": True, "leakage_status": "FATAL_STRUCTURAL_LEAKAGE", "explanation": "Requires experimentally solved mutant crystal structure"},
        {"feature": "ca_displacement", "origin": "C-alpha coordinate shift between WT and experimental MUT", "allowed_at_inference": False, "target_dependency": True, "leakage_status": "FATAL_STRUCTURAL_LEAKAGE", "explanation": "Requires experimentally solved mutant crystal structure"},
        {"feature": "internal_deformation", "origin": "Local backbone deformation of experimental MUT structure", "allowed_at_inference": False, "target_dependency": True, "leakage_status": "FATAL_STRUCTURAL_LEAKAGE", "explanation": "Requires experimentally solved mutant crystal structure"}
    ]

    df_out = pd.DataFrame(features_audited)
    out_csv = RESULTS_DIR / "STAGE27_FEATURE_LEAKAGE_AUDIT.csv"
    df_out.to_csv(out_csv, index=False)

    clean_count = (df_out['leakage_status'] == 'CLEAN').sum()
    leak_count = (df_out['leakage_status'] != 'CLEAN').sum()

    print(f"Audited {len(df_out)} features:")
    print(f"  Clean / Valid at inference:           {clean_count}")
    print(f"  Fatal Post-Mutation Structural Leaks: {leak_count}")
    for _, r in df_out[df_out['leakage_status'] != 'CLEAN'].iterrows():
        print(f"    - {r['feature']:24s} | Origin: {r['origin']}")

    print(f"\nSaved feature audit to {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
