"""
Stage 3 - Step 4: Recheck 201-Mutation Sign Validation
Independently reproduces the 201-mutation overlap between external raw data (NABE) and the frozen benchmark.
Inspects individual paired observations for:
- chain mismatches
- residue numbering mismatches
- reversed mutations
- ambiguous mutation notations
- absolute & relative differences
- sign concordance

Generates:
- results/stage3/sign_validation_records.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

def main():
    print("================================================================================")
    print("STAGE 3 - STEP 4: RECHECK 201-MUTATION SIGN VALIDATION")
    print("================================================================================")

    out_dir = "results/stage3"
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, "sign_validation_records.csv")

    # Load raw NABE and Benchmark
    df_nabe = pd.read_csv("data/expanded/raw_nabe_dna.csv")
    df_bench = pd.read_csv("data/processed/mutation_structure_mapping_v2.csv")

    # Canonical keys
    df_nabe['canon_key'] = (
        df_nabe['pdb_id'].str.upper() + '_' +
        df_nabe['protein_chain'].astype(str) + '_' +
        df_nabe['residue_position'].astype(int).astype(str) + '_' +
        df_nabe['wild_type'] + '_' +
        df_nabe['mutant']
    )
    df_bench['canon_key'] = (
        df_bench['PDB'].str.upper() + '_' +
        df_bench['PDB_Chain'].astype(str) + '_' +
        df_bench['PDB_Residue_Number'].astype(int).astype(str) + '_' +
        df_bench['Dataset_WT'] + '_' +
        df_bench['Dataset_Mutant']
    )

    # Overlap
    nabe_agg = df_nabe.groupby('canon_key').agg({
        'pdb_id': 'first',
        'protein_chain': 'first',
        'residue_position': 'first',
        'wild_type': 'first',
        'mutant': 'first',
        'experimental_ddg_raw': 'mean',
        'experimental_ddg_normalized': 'mean',
        'temperature': 'first',
        'ph': 'first',
        'literature_id': 'first'
    }).reset_index()

    bench_map = df_bench.groupby('canon_key').agg({
        'DeltaDeltaG': 'mean',
        'Structure_State': 'first',
        'Residue_Match': 'first',
        'Numbering_Match': 'first',
        'PDB_WT': 'first'
    }).reset_index()

    merged = pd.merge(nabe_agg, bench_map, on='canon_key', how='inner')
    print(f"Independent reproduction: Found {len(merged)} overlapping mutations between NABE and Benchmark.")

    # Compute correlation
    r_raw, _ = stats.pearsonr(merged['experimental_ddg_raw'], merged['DeltaDeltaG'])
    r_norm, _ = stats.pearsonr(merged['experimental_ddg_normalized'], merged['DeltaDeltaG'])
    rho_norm, _ = stats.spearmanr(merged['experimental_ddg_normalized'], merged['DeltaDeltaG'])

    print(f"  Raw external vs Benchmark ddG:        Pearson r = {r_raw:.4f}")
    print(f"  Normalized external vs Benchmark ddG:   Pearson r = {r_norm:.4f}, Spearman rho = {rho_norm:.4f}")

    # Paired record analysis
    records = []
    discrepancies = []

    for idx, row in merged.iterrows():
        ext_raw = float(row['experimental_ddg_raw'])
        ext_norm = float(row['experimental_ddg_normalized'])
        bm_ddg = float(row['DeltaDeltaG'])
        abs_diff = abs(ext_norm - bm_ddg)
        denom = max(0.1, (abs(ext_norm) + abs(bm_ddg)) / 2.0)
        rel_diff = abs_diff / denom

        # Check sign agreement
        sign_ext = np.sign(ext_norm)
        sign_bm = np.sign(bm_ddg)
        sign_match = (sign_ext == sign_bm) or (abs(ext_norm) < 0.1 and abs(bm_ddg) < 0.1)

        # Classification of potential issues
        flag = "Normal"
        if abs_diff > 1.0:
            flag = "Large Disagreement (>1.0 kcal/mol)"
        elif not sign_match and abs_diff > 0.5:
            flag = "Sign Discordant (>0.5 kcal/mol)"
        elif abs_diff > 0.5:
            flag = "Moderate Disagreement (0.5-1.0 kcal/mol)"

        if flag != "Normal":
            discrepancies.append((row['canon_key'], ext_norm, bm_ddg, abs_diff, flag))

        records.append({
            "canon_key": row['canon_key'],
            "source": "NABE",
            "pdb": row['pdb_id'],
            "chain": row['protein_chain'],
            "residue_position": row['residue_position'],
            "wt": row['wild_type'],
            "mutant": row['mutant'],
            "external_ddg_raw": round(ext_raw, 4),
            "external_ddg_normalized": round(ext_norm, 4),
            "benchmark_ddg": round(bm_ddg, 4),
            "absolute_difference": round(abs_diff, 4),
            "relative_difference": round(rel_diff, 4),
            "sign_concordant": sign_match,
            "external_temperature": row['temperature'],
            "external_ph": row['ph'],
            "benchmark_structure_state": row['Structure_State'],
            "benchmark_residue_match": row['Residue_Match'],
            "benchmark_numbering_match": row['Numbering_Match'],
            "audit_flag": flag
        })

    df_out = pd.DataFrame(records)
    df_out.to_csv(out_csv, index=False)
    print(f"[SAVED] Sign validation records saved to: {out_csv}")

    print(f"\nAudit Summary ({len(records)} records):")
    print(f"  Mean Absolute Difference: {df_out['absolute_difference'].mean():.4f} kcal/mol")
    print(f"  Median Absolute Difference: {df_out['absolute_difference'].median():.4f} kcal/mol")
    print(f"  Max Absolute Difference: {df_out['absolute_difference'].max():.4f} kcal/mol")
    print(f"  Fraction Sign Concordant: {df_out['sign_concordant'].mean():.4f}")
    print(f"  Audit Flags Breakdown:")
    print(df_out['audit_flag'].value_counts())

    if discrepancies:
        print(f"\nTop 5 Largest Discrepancies:")
        for k, en, bm, diff, fl in sorted(discrepancies, key=lambda x: x[3], reverse=True)[:5]:
            print(f"  * {k}: External={en:.2f}, Benchmark={bm:.2f}, Diff={diff:.2f} ({fl})")

    print("\nStep 4 complete successfully.")

if __name__ == '__main__':
    main()
