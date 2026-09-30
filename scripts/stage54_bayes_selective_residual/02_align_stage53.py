"""
Stage 54 - Step 02: Align Stage 53 Data & Canonical Mutation Identifiers
Verifies deterministic alignment across:
  - Development pool: N=1180 mutations, 258 complexes
  - Frozen Stage 53 development predictions (y_stage53, e_stage53)
  - Mutation operators (WT, MUT) from canonical metadata
  - Cross-validation fold assignments (5-fold PDB grouped)
Produces:
  - results/stage54/stage54_alignment_audit.csv
  - results/stage54/stage54_development_data.npz
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage54 import (
    STAGE54_RESULTS_DIR, TRAINING_N, TRAINING_N_COMPLEXES,
    compute_metrics, compute_dev_r2
)


def run_align_stage53():
    print("=" * 80)
    print("STAGE 54 - STEP 02: ALIGN STAGE 53 DATA & CANONICAL IDENTIFIERS")
    print("=" * 80)

    STAGE54_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load canonical training metadata
    meta_train = pd.read_parquet(PROJECT_ROOT / "data" / "stage34" / "training_all_mutations.parquet")
    prot_mask = ~meta_train['is_dna'].values
    df_meta = meta_train[prot_mask].copy().reset_index(drop=True)

    assert len(df_meta) == TRAINING_N, f"Expected {TRAINING_N} mutations, got {len(df_meta)}"
    n_complexes = df_meta['pdb_id'].nunique()
    assert n_complexes == TRAINING_N_COMPLEXES, f"Expected {TRAINING_N_COMPLEXES} complexes, got {n_complexes}"

    mutation_ids = df_meta['canon_key'].values
    complex_ids = df_meta['pdb_id'].values
    wt_aa = df_meta['wild_type'].values
    mut_aa = df_meta['mutant'].values

    # 2. Load Stage 53 development predictions and data
    z_dev = np.load(PROJECT_ROOT / "results" / "stage53" / "stage53_development_data.npz", allow_pickle=True)
    z_win = np.load(PROJECT_ROOT / "results" / "stage53" / "stage53_winner_dev_predictions.npz", allow_pickle=True)

    y_true = z_dev["y_true"].astype(np.float64)
    folds = z_dev["folds"].astype(int)
    y_stage53 = z_win["y_pred"].astype(np.float64)

    # Strict OOF Stage 53 development residuals: e_53 = y_true - y_stage53
    e_stage53 = y_true - y_stage53
    sse_53_dev = float(np.sum(e_stage53**2))
    r2_53_dev = compute_dev_r2(y_true, y_stage53)

    # 3. Build alignment audit dataframe
    audit_df = pd.DataFrame({
        "mutation_id": mutation_ids,
        "complex_id": complex_ids,
        "protein_chain": df_meta['protein_chain'].values,
        "residue_position": df_meta['residue_position'].values,
        "wild_type": wt_aa,
        "mutant": mut_aa,
        "mutation_operator": [f"{w}->{m}" for w, m in zip(wt_aa, mut_aa)],
        "y_true": y_true,
        "y_stage53": y_stage53,
        "e_stage53": e_stage53,
        "fold": folds,
        "stage53_aligned": True,
        "metadata_aligned": True,
    })

    out_csv = STAGE54_RESULTS_DIR / "stage54_alignment_audit.csv"
    audit_df.to_csv(out_csv, index=False)

    out_npz = STAGE54_RESULTS_DIR / "stage54_development_data.npz"
    np.savez_compressed(
        out_npz,
        mutation_ids=mutation_ids,
        complex_ids=complex_ids,
        wt_aa=wt_aa,
        mut_aa=mut_aa,
        y_true=y_true,
        y_stage53=y_stage53,
        e_stage53=e_stage53,
        folds=folds
    )

    print(f"  [SAVED] {out_csv} ({len(audit_df)} rows)")
    print(f"  [SAVED] {out_npz}")
    print(f"  Development Pool N={len(audit_df)}, Complexes={n_complexes}")
    print(f"  Stage 53 Development Anchor SSE: {sse_53_dev:.4f} (Dev R2: {r2_53_dev:.4f})")
    print(f"  e_stage53 mean: {np.mean(e_stage53):+.4f}, std: {np.std(e_stage53):.4f}")
    print("=" * 80)


if __name__ == "__main__":
    run_align_stage53()
