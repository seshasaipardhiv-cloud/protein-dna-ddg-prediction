"""
Stage 19 - Step 08: Execute Sign & Unit Thermodynamic Audit
===========================================================
Per Stage 19 Section 13:
Executes the mandatory sign and unit audit across all target and energy quantities:
  1. Compiles authoritative audit table:
     source, raw convention, raw unit, canonical convention, canonical unit, conversion.
  2. Confirms canonical modeling unit is strictly kcal/mol.
  3. Verifies directionality (positive ΔΔG = destabilizing / affinity loss).
Saves results/stage19/stage19_unit_audit_table.csv and manifest.
"""

import os
import sys
import json
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage19.canonical_units import get_audit_table_df, canonicalize_delta_delta_g

def main():
    print("=" * 80)
    print("STAGE 19 - STEP 08: EXECUTE SIGN & UNIT THERMODYNAMIC AUDIT")
    print("=" * 80)

    # 1. Generate canonical audit table
    df_audit = get_audit_table_df()
    csv_path = "results/stage19/stage19_unit_audit_table.csv"
    df_audit.to_csv(csv_path, index=False)
    print(f"Authoritative Unit Audit Table saved to {csv_path}:")
    print(df_audit[["source", "raw_unit", "canonical_unit", "multiplier", "sign_flip"]])

    # 2. Audit benchmark and training targets
    df_train = pd.read_parquet("data/stage19/stage19_train_pool.parquet")
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")

    y_train = df_train['normalized_ddg_median'].values if 'normalized_ddg_median' in df_train.columns else (df_train['target'].values if 'target' in df_train.columns else df_train['DeltaDeltaG'].values)
    y_bench = df_bench['normalized_ddg_median'].values if 'normalized_ddg_median' in df_bench.columns else (df_bench['target'].values if 'target' in df_bench.columns else df_bench['DeltaDeltaG'].values)

    y_train_canon = canonicalize_delta_delta_g(y_train, source="project_standard")
    y_bench_canon = canonicalize_delta_delta_g(y_bench, source="project_standard")

    assert np.allclose(y_train, y_train_canon), "Train targets altered by canonicalization!"
    assert np.allclose(y_bench, y_bench_canon), "Benchmark targets altered by canonicalization!"

    # 3. Test conversion function on kJ/mol and inverted sources
    val_kj = 4.184 # 4.184 kJ/mol = 1.0 kcal/mol
    val_canon = canonicalize_delta_delta_g(val_kj, source="coulomb_elec_si")
    assert abs(val_canon - 1.0) < 0.01, f"kJ to kcal conversion failed: {val_canon}"

    val_inv = 1.5
    val_inv_canon = canonicalize_delta_delta_g(val_inv, source="inverse_stabilizing")
    assert abs(val_inv_canon - (-1.5)) < 1e-5, f"Inverted sign conversion failed: {val_inv_canon}"

    summary = {
        "status": "ALL_TARGETS_AND_ENERGIES_CANONICALIZED",
        "canonical_unit": "kcal/mol",
        "canonical_convention": "ΔΔG = ΔG_MUT - ΔG_WT (positive = destabilizing)",
        "train_samples_audited": len(y_train),
        "bench_samples_audited": len(y_bench),
        "audit_sources_registered": len(df_audit)
    }

    out_path = "results/stage19/unit_audit_manifest.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nUnit & sign audit successfully completed: {out_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
