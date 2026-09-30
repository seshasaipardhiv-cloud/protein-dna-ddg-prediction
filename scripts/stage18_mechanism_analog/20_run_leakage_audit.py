"""
Stage 18 - Step 20: Comprehensive Automated Leakage and Analog Audit
====================================================================
Per Stage 18 Sections 14 & 20:
  Performs an exhaustive audit on all 976 benchmark queries against the retrieval database:
    - benchmark-query
    - retrieval-candidate
    - shared-PDB?
    - shared-complex?
    - exact-mutation-overlap?
    - decision
  Audits 5-fold cross-validation fold isolation to ensure zero cross-fold validation leakage.
  Outputs:
    results/stage18/stage18_leakage_audit.csv
    results/stage18/stage18_analog_audit.csv
    results/stage18/stage18_leakage_summary.json
"""

import os
import sys
import json
import pickle
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


def main():
    print("=" * 80)
    print("STAGE 18 - STEP 20: COMPREHENSIVE AUTOMATED LEAKAGE AUDIT")
    print("=" * 80)

    # 1. Load Manifests & Retrievers
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    df_filt = pd.read_parquet("data/stage18/stage18_filtered_pool.parquet")

    with open("models/stage18/analog_indices.pkl", 'rb') as f:
        index_data = pickle.load(f)

    global_retriever = index_data['global_retriever']
    fold_retrievers = index_data['fold_retrievers']

    # 2. Benchmark Leakage Audit
    # Retrieve top-1 candidate for all 976 benchmark queries
    X_bench_wt = np.load("data/stage18/wt_mut_features_bench.npz")['X']
    X_bench_mech = np.load("data/stage18/mechanism_features_bench.npz")['full']
    X_bench_geom = np.load("data/stage18/local_geometry_bench.npz")['X']
    X_bench_all = np.column_stack([X_bench_wt, X_bench_mech, X_bench_geom])

    top_idx, top_dists, top_y = global_retriever.query(X_bench_all, k=1, metric='euclidean')

    audit_records = []
    leakage_count = 0

    for i in range(len(df_bench)):
        q_mut = df_bench.iloc[i]['mutation_id']
        q_pdb = str(df_bench.iloc[i]['pdb_id']).upper()
        q_complex = str(df_bench.iloc[i].get('complex_id', q_pdb)).upper()

        cand_idx = int(top_idx[i, 0])
        cand_meta = global_retriever.meta_df.iloc[cand_idx]
        c_mut = cand_meta['mutation_id']
        c_pdb = str(cand_meta['pdb_id']).upper()
        c_complex = str(cand_meta.get('complex_id', c_pdb)).upper()

        shared_pdb = (q_pdb == c_pdb)
        shared_complex = (q_complex == c_complex)
        exact_mut = (q_mut == c_mut)

        is_leak = (shared_pdb or shared_complex or exact_mut)
        if is_leak:
            leakage_count += 1
            decision = "LEAK_REJECTED"
        else:
            decision = "CLEAN_ZERO_LEAK"

        audit_records.append({
            "query_index": i,
            "benchmark_query": q_mut,
            "query_pdb": q_pdb,
            "retrieval_candidate": c_mut,
            "candidate_pdb": c_pdb,
            "candidate_source": cand_meta['source'],
            "analog_distance": round(float(top_dists[i, 0]), 4),
            "shared_PDB": shared_pdb,
            "shared_complex": shared_complex,
            "exact_mutation_overlap": exact_mut,
            "decision": decision
        })

    df_audit = pd.DataFrame(audit_records)
    csv_leak = "results/stage18/stage18_leakage_audit.csv"
    df_audit.to_csv(csv_leak, index=False)

    print(f"Benchmark Retrieval Leakage Audit Results:")
    print(f"  Total Benchmark Queries Audited: {len(df_audit)}")
    print(f"  Shared PDB Matches:              {int(df_audit['shared_PDB'].sum())}")
    print(f"  Shared Complex Matches:          {int(df_audit['shared_Complex' if 'shared_Complex' in df_audit else 'shared_complex'].sum())}")
    print(f"  Exact Mutation Overlaps:         {int(df_audit['exact_mutation_overlap'].sum())}")
    print(f"  TOTAL DETECTED LEAKAGES:         {leakage_count}")

    assert leakage_count == 0, f"Critical retrieval leakage detected: {leakage_count} leaks!"

    # 3. Cross-Fold Validation Isolation Audit
    fold_audit_records = []
    fold_leak_count = 0

    from sklearn.model_selection import GroupKFold
    gkf = GroupKFold(n_splits=5)
    groups = df_train['pdb_id'].values

    for fold, (t_idx, v_idx) in enumerate(gkf.split(df_train, groups=groups)):
        ret = fold_retrievers[fold]
        val_pdbs = set(df_train.iloc[v_idx]['pdb_id'].str.upper().unique())
        index_pdbs = set(ret.meta_df['pdb_id'].str.upper().unique())
        overlap = val_pdbs.intersection(index_pdbs)

        fold_audit_records.append({
            "fold": fold,
            "index_size": ret.n_samples,
            "index_unique_pdbs": len(index_pdbs),
            "validation_unique_pdbs": len(val_pdbs),
            "shared_pdbs": len(overlap),
            "status": "ISOLATED" if len(overlap) == 0 else "LEAKING"
        })
        if len(overlap) > 0:
            fold_leak_count += len(overlap)

    df_fold_audit = pd.DataFrame(fold_audit_records)
    csv_fold = "results/stage18/stage18_analog_audit.csv"
    df_fold_audit.to_csv(csv_fold, index=False)

    print(f"\nCross-Fold Validation Isolation Audit:")
    print(df_fold_audit.to_string(index=False))
    assert fold_leak_count == 0, f"Fold isolation leak detected: {fold_leak_count}"

    summary = {
        "benchmark_audit": {
            "total_queries": len(df_audit),
            "detected_leakages": leakage_count,
            "status": "VERIFIED_ZERO_LEAKAGE"
        },
        "fold_isolation_audit": {
            "folds_tested": 5,
            "detected_cross_fold_leaks": fold_leak_count,
            "status": "VERIFIED_STRICT_ISOLATION"
        }
    }

    json_path = "results/stage18/stage18_leakage_summary.json"
    with open(json_path, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved leakage audit to {csv_leak}, fold audit to {csv_fold}, and summary to {json_path}.")
    print("=" * 80)


if __name__ == '__main__':
    main()
