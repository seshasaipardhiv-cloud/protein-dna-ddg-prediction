"""
Stage 53 - Step 02: Align Data & Verify Deterministic Mutation Identifiers
Aligns development pool mutations (N=1180, 258 complexes) across Stage 47 OOF,
Stage 41 OOF, and Stage 34 metadata without fuzzy matching.
Computes anchor predictions y_stage47 and residual target e_stage47 = y_true - y_stage47.
Produces:
  - results/stage53/stage53_alignment_audit.csv
  - results/stage53/stage53_development_data.npz
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage53 import STAGE53_RESULTS_DIR, TRAINING_N, TRAINING_N_COMPLEXES


def run_align_data():
    print("=" * 80)
    print("STAGE 53 - STEP 02: ALIGN DATA & CANONICAL MUTATION IDENTIFIERS")
    print("=" * 80)

    STAGE53_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load canonical metadata
    meta_train = pd.read_parquet(PROJECT_ROOT / "data" / "stage34" / "training_all_mutations.parquet")
    prot_mask = ~meta_train['is_dna'].values
    df_meta = meta_train[prot_mask].copy().reset_index(drop=True)

    assert len(df_meta) == TRAINING_N, f"Expected {TRAINING_N} mutations, got {len(df_meta)}"
    n_complexes = df_meta['pdb_id'].nunique()
    assert n_complexes == TRAINING_N_COMPLEXES, f"Expected {TRAINING_N_COMPLEXES} complexes, got {n_complexes}"

    mutation_ids = df_meta['canon_key'].values
    complex_ids = df_meta['pdb_id'].values

    # 2. Load Stage 47 OOF predictions
    df_s47 = pd.read_csv(PROJECT_ROOT / "results" / "stage47" / "stage47_oof_predictions.csv")
    assert len(df_s47) == TRAINING_N
    assert np.array_equal(df_s47['complex_id'].values, complex_ids)

    y_true = df_s47['y_true'].values.astype(np.float64)
    y_stage41 = df_s47['y_stage41'].values.astype(np.float64)
    c_contact = df_s47['oof_Quadratic_Ridge'].values.astype(np.float64)
    folds = df_s47['fold'].values.astype(int)

    # Reconstruct frozen Stage 47 development prediction anchor
    # y_s47 = y_s41 + 0.25 * c_contact
    y_stage47 = y_stage41 + 0.25 * c_contact
    e_stage47 = y_true - y_stage47

    # 3. Check Stage 41 alignment from stage48 contact features
    z48 = np.load(PROJECT_ROOT / "results" / "stage48" / "stage48_contact_features.npz", allow_pickle=True)
    assert np.allclose(z48['y_s41_tr'], y_stage41)
    assert np.allclose(z48['y_true_tr'], y_true)

    # 4. Build Alignment Audit Dataframe
    audit_df = pd.DataFrame({
        "mutation_id": mutation_ids,
        "complex_id": complex_ids,
        "protein_chain": df_meta['protein_chain'].values,
        "residue_position": df_meta['residue_position'].values,
        "wild_type": df_meta['wild_type'].values,
        "mutant": df_meta['mutant'].values,
        "y_true": y_true,
        "y_stage41": y_stage41,
        "y_stage47": y_stage47,
        "e_stage47": e_stage47,
        "c_contact": c_contact,
        "fold": folds,
        "stage47_aligned": True,
        "stage41_aligned": True,
        "metadata_aligned": True,
    })

    out_csv = STAGE53_RESULTS_DIR / "stage53_alignment_audit.csv"
    audit_df.to_csv(out_csv, index=False)

    out_npz = STAGE53_RESULTS_DIR / "stage53_development_data.npz"
    np.savez_compressed(
        out_npz,
        mutation_ids=mutation_ids,
        complex_ids=complex_ids,
        y_true=y_true,
        y_stage41=y_stage41,
        y_stage47=y_stage47,
        e_stage47=e_stage47,
        c_contact=c_contact,
        folds=folds
    )

    sse_41 = float(np.sum((y_true - y_stage41)**2))
    sse_47 = float(np.sum(e_stage47**2))

    print(f"  [SAVED] {out_csv} ({len(audit_df)} rows)")
    print(f"  [SAVED] {out_npz}")
    print(f"  Dev Pool N={len(audit_df)}, Complexes={n_complexes}")
    print(f"  Stage 41 Dev SSE: {sse_41:.4f}")
    print(f"  Stage 47 Dev SSE: {sse_47:.4f} (Delta SSE vs S41: {sse_47 - sse_41:+.4f})")
    print(f"  e_stage47 mean: {np.mean(e_stage47):+.4f}, std: {np.std(e_stage47):.4f}")
    print("=" * 80)


if __name__ == "__main__":
    run_align_data()
