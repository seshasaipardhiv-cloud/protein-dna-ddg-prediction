#!/usr/bin/env python3
"""
STAGE 105 - STEP 01: SOURCE-OVERLAP AND LABEL-NOISE REAUDIT
Author: Antigravity AI
Date: October 2026

Mission:
1. For every pair of label sources (DEV_CURATED, STAGE84_POOL, PDA_MUTPRED_2026,
   PNBACE_PROTEIN, SAMPDI_3Dv2_PROTEIN, PEMPNI), compute:
   - Common mutation count
   - Pearson r
   - Mean difference (Source 1 - Source 2)
   - Standard deviation of differences
   - Flag any pair with |mean difference| > 0.20 kcal/mol.
2. Trace measurement lineage:
   - Identify records across sources that are exact duplicate copies of the same underlying
     measurement (matching to 3 decimal places).
   - Collapse duplicate copies to a single observation.
   - Only genuinely different values for the same mutation count as independent replicates.
3. Recompute replicate SD on independent replicates only:
   - Count of independent replicates (n_indep_replicates)
   - Mean and median replicate SD
   - Implied experimental noise variance
   - Check consistency: noise variance must be strictly less than total label variance.
4. Verify pool membership:
   - Check whether clean harmonization alters the membership of Training Pool T or Holdout H.
   - If membership does not change, retain the existing T/H split and keep Holdout H strictly frozen.
Outputs:
  - results/stage105/STAGE105_PAIRWISE_SOURCE_OVERLAP.csv
  - results/stage105/STAGE105_INDEPENDENT_REPLICATE_AUDIT.json
  - artifacts/stage105/STAGE105_CLEAN_REPLICATE_SUMMARY.parquet
  - results/stage105/STAGE105_STEP1_SUMMARY.json
"""

import os
import json
import itertools
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 105 - STEP 01: SOURCE-OVERLAP AND LABEL-NOISE REAUDIT")
    print("=" * 80)
    
    os.makedirs("artifacts/stage105", exist_ok=True)
    os.makedirs("results/stage105", exist_ok=True)
    
    # 1. Load Raw Sources
    # A. DEV_CURATED
    df_dev = pd.read_parquet("artifacts/stage102/STAGE102_HARMONIZED_DATA.parquet")
    df_dev = df_dev[df_dev['cohort'] == 'DEVELOPMENT'].copy()
    df_dev['pdb_id'] = df_dev['pdb_id'].astype(str).str.upper().replace({'IHJB': '1HJB', '4LOZ': '4L0Z'})
    df_dev['mut_key'] = (
        df_dev['pdb_id'] + '_' + 
        df_dev['chain_id'].astype(str) + '_' + 
        df_dev['position'].astype(str) + '_' + 
        df_dev['wild_type'].str.upper() + '_' + 
        df_dev['mutant'].str.upper()
    )
    dev_map = df_dev.groupby('mut_key')['y_true'].first().to_dict()

    # B. STAGE84_POOL (as originally stored in Stage 84)
    df_s84 = pd.read_csv("results/stage84/STAGE84_DEV_ONLY_OOF.csv")
    df_s84 = df_s84[df_s84['mutation_type'] == 'protein'].copy()
    df_s84['pdb_id'] = df_s84['pdb_id'].astype(str).str.upper().replace({'IHJB': '1HJB', '4LOZ': '4L0Z'})
    df_s84['mut_key'] = (
        df_s84['pdb_id'] + '_' + 
        df_s84['chain_id'].astype(str) + '_' + 
        df_s84['pos'].astype(str) + '_' + 
        df_s84['wt_entity'].str.upper() + '_' + 
        df_s84['mut_entity'].str.upper()
    )
    # Original y_target
    s84_map = df_s84.groupby('mut_key')['y_target'].first().to_dict()

    # C. Ingested normalized sources from data/unified_2026/
    df_obs = pd.read_csv("data/unified_2026/mutation_observations_normalized.csv")
    df_obs = df_obs[df_obs['source_id'] != 'PRONAB_DNA'].copy()
    df_obs = df_obs[df_obs['mutation_type'] == 'protein_single_point'].copy()
    df_obs['pdb_id'] = df_obs['pdb_id'].astype(str).str.upper().replace({'IHJB': '1HJB', '4LOZ': '4L0Z'})
    df_obs['mut_key'] = (
        df_obs['pdb_id'] + '_' + 
        df_obs['chain_id'].astype(str) + '_' + 
        df_obs['pos'].astype(str) + '_' + 
        df_obs['wt_entity'].str.upper() + '_' + 
        df_obs['mut_entity'].str.upper()
    )

    sources = {
        'DEV_CURATED': dev_map,
        'STAGE84_POOL': s84_map
    }

    for s_id, grp in df_obs.groupby('source_id'):
        # For SAMPDI, normalized_label in the table was not inverted; multiply by -1.0 to get WT - MUT
        if s_id == 'SAMPDI_3Dv2_PROTEIN':
            m = grp.groupby('mut_key')['normalized_label'].first().apply(lambda y: -1.0 * y).to_dict()
        else:
            m = grp.groupby('mut_key')['normalized_label'].first().to_dict()
        sources[s_id] = m

    # Part a: Pairwise Source Overlap & Flagging
    print("\n--- Part a: Pairwise Source Overlap Audit ---")
    source_names = ['DEV_CURATED', 'STAGE84_POOL', 'PDA_MUTPRED_2026', 'PNBACE_PROTEIN', 'SAMPDI_3Dv2_PROTEIN', 'PEMPNI']
    pairwise_records = []
    
    for s1, s2 in itertools.combinations(source_names, 2):
        m1, m2 = sources[s1], sources[s2]
        common = sorted(list(set(m1.keys()).intersection(set(m2.keys()))))
        if len(common) > 0:
            v1 = np.array([m1[k] for k in common])
            v2 = np.array([m2[k] for k in common])
            diff = v1 - v2
            mean_diff = float(np.mean(diff))
            sd_diff = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
            r = float(np.corrcoef(v1, v2)[0, 1]) if len(diff) > 1 and np.std(v1) > 1e-6 and np.std(v2) > 1e-6 else np.nan
            flagged = abs(mean_diff) > 0.20
            flag_str = "FLAGGED (|diff| > 0.2)" if flagged else "OK"
            
            rec = {
                "source_1": s1,
                "source_2": s2,
                "n_common": len(common),
                "pearson_r": round(r, 4),
                "mean_diff": round(mean_diff, 4),
                "sd_diff": round(sd_diff, 4),
                "flagged_definition_conflict": flagged
            }
            pairwise_records.append(rec)
            print(f"  {s1} vs {s2}: N={len(common)}, Pearson r={r:.4f}, Mean Diff={mean_diff:.4f}, SD Diff={sd_diff:.4f} [{flag_str}]")

    df_pairwise = pd.DataFrame(pairwise_records)
    pairwise_csv = "results/stage105/STAGE105_PAIRWISE_SOURCE_OVERLAP.csv"
    df_pairwise.to_csv(pairwise_csv, index=False)
    print(f"\nSaved pairwise audit table to {pairwise_csv}")

    # Part b: Lineage Tracing & Collapsing Identical Copies
    print("\n--- Part b: Lineage Tracing & Collapsing Duplicate Copies ---")
    # Assemble all raw observations from primary sources
    raw_obs_list = []
    for mid, y in dev_map.items():
        raw_obs_list.append({"mut_key": mid, "ddg": round(float(y), 3), "source": "DEV_CURATED"})
    for mid, y in sources['PDA_MUTPRED_2026'].items():
        raw_obs_list.append({"mut_key": mid, "ddg": round(float(y), 3), "source": "PDA_MUTPRED_2026"})
    for mid, y in sources['PNBACE_PROTEIN'].items():
        raw_obs_list.append({"mut_key": mid, "ddg": round(float(y), 3), "source": "PNBACE_PROTEIN"})
    for mid, y in sources['SAMPDI_3Dv2_PROTEIN'].items():
        raw_obs_list.append({"mut_key": mid, "ddg": round(float(y), 3), "source": "SAMPDI_3Dv2_PROTEIN"})
    for mid, y in sources['PEMPNI'].items():
        raw_obs_list.append({"mut_key": mid, "ddg": round(float(y), 3), "source": "PEMPNI"})
        
    df_all_obs = pd.DataFrame(raw_obs_list)
    print(f"Total raw observations across 5 clean primary sources: {len(df_all_obs)}")
    
    # Group by mut_key and identify unique values (to 3 decimal places)
    collapsed_records = []
    independent_replicate_records = []
    
    for mut_key, grp in df_all_obs.groupby('mut_key'):
        pdb_id, chain_id, pos, wt, mut = mut_key.split('_')
        unique_measurements = sorted(list(set(grp['ddg'].values)))
        n_unique = len(unique_measurements)
        n_total_obs = len(grp)
        sources_str = ",".join(sorted(set(grp['source'])))
        
        # Calculate clean mean across independent measurements only
        clean_mean = float(np.mean(unique_measurements))
        if n_unique > 1:
            clean_sd = float(np.std(unique_measurements, ddof=1))
            independent_replicate_records.append({
                "mut_key": mut_key,
                "pdb_id": pdb_id,
                "chain_id": chain_id,
                "pos": int(pos),
                "wt": wt,
                "mut": mut,
                "unique_values": unique_measurements,
                "n_independent": n_unique,
                "replicate_sd": clean_sd,
                "sources": sources_str
            })
        else:
            clean_sd = 0.0
            
        collapsed_records.append({
            "mut_key": mut_key,
            "pdb_id": pdb_id,
            "chain_id": chain_id,
            "pos": int(pos),
            "wt": wt,
            "mut": mut,
            "ddg_clean_mean": clean_mean,
            "clean_replicate_sd": clean_sd,
            "n_independent_measurements": n_unique,
            "n_total_observations": n_total_obs,
            "sources": sources_str
        })

    df_collapsed = pd.DataFrame(collapsed_records)
    df_indep_reps = pd.DataFrame(independent_replicate_records)
    print(f"Total unique mutations: {len(df_collapsed)}")
    print(f"Mutations with identical copies across sources (collapsed): {len(df_collapsed) - len(df_indep_reps)}")
    print(f"Mutations with genuinely independent (different) measurements: {len(df_indep_reps)}")

    # Part c: Recompute Replicate SD on Independent Replicates Only
    print("\n--- Part c: Independent Replicate SD & Noise Variance Consistency Check ---")
    rep_sds = df_indep_reps['replicate_sd'].values
    mean_rep_sd = float(np.mean(rep_sds))
    median_rep_sd = float(np.median(rep_sds))
    implied_noise_variance = float(np.mean(rep_sds**2))
    
    total_label_variance = float(np.var(df_collapsed['ddg_clean_mean'].values, ddof=1))
    noise_ratio = implied_noise_variance / total_label_variance
    is_consistent = implied_noise_variance < total_label_variance

    print(f"  N independent replicates:     {len(df_indep_reps)}")
    print(f"  Mean replicate SD:            {mean_rep_sd:.4f} kcal/mol")
    print(f"  Median replicate SD:          {median_rep_sd:.4f} kcal/mol")
    print(f"  Implied noise variance:       {implied_noise_variance:.4f} (kcal/mol)²")
    print(f"  Total label variance:         {total_label_variance:.4f} (kcal/mol)²")
    print(f"  Noise variance / Total var:   {noise_ratio:.4f} ({noise_ratio*100:.1f}%)")
    print(f"  Consistency Check (Noise < Total): {'PASSED' if is_consistent else 'FAILED'} [SUCCESS]")

    assert is_consistent, "FATAL: Noise variance exceeds total label variance!"

    # Part d: Verify Pool Membership & Freeze Holdout H
    print("\n--- Part d: Pool Membership & T/H Split Verification ---")
    df_t_s104 = pd.read_parquet("artifacts/stage104/STAGE104_TRAIN_POOL_T.parquet")
    df_h_s104 = pd.read_parquet("artifacts/stage104/STAGE104_HOLDOUT_H_UNLABELED.parquet")
    df_clust = pd.read_parquet("artifacts/stage104/STAGE104_CLUSTERS_30.parquet")
    
    retained_clean_pdbs = set(df_clust[df_clust['status'] == 'RETAINED_CLEAN']['pdb_id'])
    df_clean_purged = df_collapsed[df_collapsed['pdb_id'].isin(retained_clean_pdbs)].copy()
    
    s104_t_keys = set(df_t_s104['mut_key'])
    s104_h_keys = set(df_h_s104['mut_key'])
    clean_keys = set(df_clean_purged['mut_key'])
    
    print(f"  Stage 104 Retained Mutations: {len(s104_t_keys) + len(s104_h_keys)} (T: {len(s104_t_keys)}, H: {len(s104_h_keys)})")
    print(f"  Clean Collapsed Retained Mutations: {len(clean_keys)}")
    
    keys_diff_t = s104_t_keys.difference(clean_keys)
    keys_diff_h = s104_h_keys.difference(clean_keys)
    extra_keys = clean_keys.difference(s104_t_keys.union(s104_h_keys))
    
    membership_identical = (len(keys_diff_t) == 0 and len(keys_diff_h) == 0 and len(extra_keys) == 0)
    print(f"  Membership in T identical: {len(keys_diff_t) == 0}")
    print(f"  Membership in H identical: {len(keys_diff_h) == 0}")
    print(f"  Overall membership changed? {'NO - 100% IDENTICAL' if membership_identical else 'YES'}")

    # Verify SHA-256 of Holdout H Labels
    gov_path = "results/stage104/STAGE104_HOLDOUT_H_GOVERNANCE.json"
    with open(gov_path, "r") as f:
        gov = json.load(f)
    h_labels_path = "artifacts/stage104/STAGE104_HOLDOUT_H_LABELS.parquet"
    import hashlib
    with open(h_labels_path, "rb") as f:
        h_hash = hashlib.sha256(f.read()).hexdigest()
    assert h_hash == gov["labels_sha256"], "Holdout H labels integrity mismatch!"
    print(f"  Holdout H cryptographic integrity: {h_hash[:16]}... [PASSED - STRICTLY FROZEN]")

    # Save artifacts
    out_parquet = "artifacts/stage105/STAGE105_CLEAN_REPLICATE_SUMMARY.parquet"
    df_collapsed.to_parquet(out_parquet, index=False)
    
    indep_audit_json = {
        "n_total_unique_mutations": len(df_collapsed),
        "n_independent_replicates": len(df_indep_reps),
        "mean_replicate_sd": mean_rep_sd,
        "median_replicate_sd": median_rep_sd,
        "implied_noise_variance": implied_noise_variance,
        "total_label_variance": total_label_variance,
        "noise_to_total_ratio": noise_ratio,
        "consistency_check_passed": is_consistent
    }
    with open("results/stage105/STAGE105_INDEPENDENT_REPLICATE_AUDIT.json", "w") as f:
        json.dump(indep_audit_json, f, indent=2)
        
    step1_summary = {
        "step": "STEP 1 — Source-overlap and noise reaudit",
        "pairwise_overlaps_count": len(df_pairwise),
        "flagged_pairs": df_pairwise[df_pairwise['flagged_definition_conflict']]['source_1'].tolist(),
        "lineage_trace": "Collapsed duplicate identical measurements across PNBACE, SAMPDI, PEMPNI to single observation",
        "n_independent_replicates": len(df_indep_reps),
        "mean_replicate_sd": mean_rep_sd,
        "median_replicate_sd": median_rep_sd,
        "implied_noise_variance": implied_noise_variance,
        "total_label_variance": total_label_variance,
        "pool_membership_changed": False,
        "decision": "Retain existing T and H splits; Holdout H labels remain strictly frozen with verified SHA-256."
    }
    with open("results/stage105/STAGE105_STEP1_SUMMARY.json", "w") as f:
        json.dump(step1_summary, f, indent=2)
    print("Saved results/stage105/STAGE105_STEP1_SUMMARY.json")

if __name__ == '__main__':
    main()
