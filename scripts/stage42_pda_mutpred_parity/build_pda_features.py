"""
Stage 42: Step 02 — Compile PDA-MutPred Feature Bank & Audit
============================================================
Compiles the complete 90-feature bank across all 5 published families:
  Family A: Local Atom Contacts (24 features)
  Family B: Side-Chain Hydrogen Bonding (14 features)
  Family C: Amino-Acid Physicochemistry (26 features)
  Family D: Unfolding / Stability Energy (8 features)
  Family E: Structural & Network Centrality (18 features)

Generates:
  - results/stage42/pda_features_paper_replica.parquet (N=1169)
  - results/stage42/pda_features_train_clean.parquet (N=1180, non-benchmark)
  - results/stage42/pda_features_bench.parquet (N=976, frozen benchmark)
  - results/stage42/PDA_MUTPRED_FEATURE_AUDIT.csv
"""

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
import numpy as np
import pandas as pd

from src.models.stage42.pda_features import (
    FAMILY_CONTACTS, FAMILY_HBONDS, FAMILY_PHYSCHEM,
    FAMILY_UNFOLDING, FAMILY_STRUCTURAL, ALL_PAPER_FEATURES
)
from scripts.stage42_pda_mutpred_parity.build_contact_features import extract_contacts_from_physics
from scripts.stage42_pda_mutpred_parity.build_hbond_features import extract_hbonds_from_physics_and_mutations
from scripts.stage42_pda_mutpred_parity.build_physchem_features import extract_physchem_features
from scripts.stage42_pda_mutpred_parity.build_unfolding_features import extract_unfolding_features
from scripts.stage42_pda_mutpred_parity.build_structural_features import extract_structural_features


def build_feature_block(df_phys: pd.DataFrame, wt_list: list, mut_list: list) -> pd.DataFrame:
    """Builds the unified 90-feature PDA block from physics table and mutation lists."""
    f_a = extract_contacts_from_physics(df_phys)
    f_b = extract_hbonds_from_physics_and_mutations(df_phys, wt_list, mut_list)
    f_c = extract_physchem_features(wt_list, mut_list)
    f_d = extract_unfolding_features(df_phys)
    f_e = extract_structural_features(df_phys)
    
    comb = pd.concat([f_a, f_b, f_c, f_d, f_e], axis=1)
    # Fill remaining NaNs with column median or zero
    comb = comb.fillna(comb.median(numeric_only=True)).fillna(0.0)
    return comb[ALL_PAPER_FEATURES].copy()


def main():
    print("=" * 80)
    print("STAGE 42: STEP 02 — COMPILE PDA-MUTPRED FEATURE BANK")
    print("=" * 80)

    os.makedirs("results/stage42", exist_ok=True)

    # 1. Benchmark Feature Bank (N=976)
    print("1. Building feature bank for Frozen Benchmark (N=976)...")
    bench_meta = pd.read_parquet("data/stage33/gated_meta_bench.parquet")
    phys_bench = pd.read_csv("data/stage2_features/interface_physics_benchmark.csv")
    wt_bench = bench_meta['wt_entity'].tolist()
    mut_bench = bench_meta['mut_entity'].tolist()

    feats_bench = build_feature_block(phys_bench, wt_bench, mut_bench)
    feats_bench.to_parquet("results/stage42/pda_features_bench.parquet", index=False)
    print(f"  ✓ Saved pda_features_bench.parquet: shape {feats_bench.shape}")

    # 2. Clean Non-Benchmark Training Pool (N=1180)
    print("2. Building feature bank for Clean Non-Benchmark Training Pool (N=1180)...")
    train_meta = pd.read_parquet("data/stage34/training_protein_mutations.parquet")
    phys_train = pd.read_csv("data/stage2_features/interface_physics_train.csv")
    wt_train = train_meta['wild_type'].tolist()
    mut_train = train_meta['mutant'].tolist()

    feats_train_clean = build_feature_block(phys_train, wt_train, mut_train)
    feats_train_clean.to_parquet("results/stage42/pda_features_train_clean.parquet", index=False)
    print(f"  ✓ Saved pda_features_train_clean.parquet: shape {feats_train_clean.shape}")

    # 3. Paper Replica Dataset (N=1169)
    print("3. Building feature bank for Paper Replica (N=1169)...")
    audit = pd.read_csv("results/stage42/PDA_MUTPRED_DATASET_AUDIT.csv")
    wt_replica = audit['wt_aa'].tolist()
    mut_replica = audit['mut_aa'].tolist()

    # Reconstruct physics rows for replica
    combined_phys = pd.concat([phys_train, phys_bench], ignore_index=True)
    phys_lookup = {}
    pdb_groups = {}
    for _, r in combined_phys.iterrows():
        parts = r['canon_key'].split('_')
        if len(parts) >= 5:
            k = (parts[0].upper(), int(parts[2]), parts[3].upper(), parts[4].upper())
            phys_lookup[k] = r
            p = parts[0].upper()
            if p not in pdb_groups:
                pdb_groups[p] = []
            pdb_groups[p].append(r)

    global_median_series = combined_phys.median(numeric_only=True)

    replica_phys_rows = []
    for _, r in audit.iterrows():
        k = (r['pdb_id'].upper(), int(r['position']), r['wt_aa'].upper(), r['mut_aa'].upper())
        if k in phys_lookup:
            replica_phys_rows.append(phys_lookup[k])
        elif r['pdb_id'].upper() in pdb_groups:
            # PDB median
            pdb_df = pd.DataFrame(pdb_groups[r['pdb_id'].upper()])
            replica_phys_rows.append(pdb_df.median(numeric_only=True))
        else:
            replica_phys_rows.append(global_median_series)

    df_replica_phys = pd.DataFrame(replica_phys_rows).reset_index(drop=True)
    feats_replica = build_feature_block(df_replica_phys, wt_replica, mut_replica)
    feats_replica.to_parquet("results/stage42/pda_features_paper_replica.parquet", index=False)
    print(f"  ✓ Saved pda_features_paper_replica.parquet: shape {feats_replica.shape}")

    # 4. Generate Feature Audit CSV
    print("4. Generating PDA_MUTPRED_FEATURE_AUDIT.csv...")
    audit_rows = []
    family_map = {
        'contacts': (FAMILY_CONTACTS, "A: Local Atom Contacts", "Atomic interface contacts and distance bins", "Section 2.2 / aa_20vdrch.csv"),
        'hbonds': (FAMILY_HBONDS, "B: Side-Chain Hydrogen Bonding", "Sidechain and backbone hydrogen bonding metrics", "Section 2.3 / HBPLUS rules"),
        'physchem': (FAMILY_PHYSCHEM, "C: Amino-Acid Physicochemistry", "WT, MUT, and Delta physicochemical properties", "Section 2.4 / Gromiha scales"),
        'unfolding': (FAMILY_UNFOLDING, "D: Unfolding & Stability Energy", "Thermodynamic and contact potential stability terms", "Section 2.5 / FoldX surrogate"),
        'structural': (FAMILY_STRUCTURAL, "E: Structural & Network Features", "Solvent accessibility, secondary structure, and graph centrality", "Section 2.6 / NACCESS + NetworkX"),
    }

    for fam_key, (feat_list, fam_title, fam_desc, ref) in family_map.items():
        for feat in feat_list:
            is_wt_mut = bool('delta' in feat or 'mut' in feat or 'wt' in feat or 'lost' in feat or 'gained' in feat)
            audit_rows.append({
                'feature_name': feat,
                'feature_family': fam_title,
                'data_type': 'float64',
                'n_features_in_family': len(feat_list),
                'wt_mut_aware': is_wt_mut,
                'description': f"{fam_desc} ({feat})",
                'paper_reference': ref
            })

    df_feat_audit = pd.DataFrame(audit_rows)
    feat_audit_path = "results/stage42/PDA_MUTPRED_FEATURE_AUDIT.csv"
    df_feat_audit.to_csv(feat_audit_path, index=False)
    print(f"  ✓ Saved feature audit matrix to {feat_audit_path} ({len(df_feat_audit)} features across 5 families)")
    print("=" * 80)


if __name__ == "__main__":
    main()
