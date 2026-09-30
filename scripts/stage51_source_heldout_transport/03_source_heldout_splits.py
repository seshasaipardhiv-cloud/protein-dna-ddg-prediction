"""
Stage 51 - Step 03: Source-Held-Out Split Generator
Generates leave-one-source-out (LOSO) and K-source held-out fold structures.

For each held-out source S_i:
  - Training portion: all development data NOT in S_i
  - Pseudo-benchmark portion: all data in S_i (acts as surrogate benchmark)
  - Transport operators learned on training portion, evaluated on pseudo-benchmark

This mimics the actual benchmark scenario (completely unseen source/assay cohort).

Outputs:
  - results/stage51/stage51_source_heldout_splits.json
  - results/stage51/stage51_source_heldout_summary.csv
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage51 import STAGE51_RESULTS_DIR, compute_dev_r2


def run_source_heldout_splits():
    print("=" * 80)
    print("STAGE 51 - STEP 03: SOURCE-HELD-OUT SPLIT GENERATOR")
    print("=" * 80)

    STAGE51_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load source group assignments
    src_path = STAGE51_RESULTS_DIR / "stage51_source_groups.csv"
    assert src_path.exists(), f"Missing source groups file (run Step 02 first): {src_path}"
    df_src = pd.read_csv(src_path, index_col=0)

    # 2. Load Stage 47 OOF predictions (full development pool)
    oof_path = PROJECT_ROOT / "results" / "stage47" / "stage47_oof_predictions.csv"
    df_oof = pd.read_csv(oof_path)

    # Align source labels
    df_oof = df_oof.reset_index(drop=True)
    if len(df_src) == len(df_oof):
        df_oof["source_label"] = df_src["source_label"].values
    elif "complex_id" in df_src.columns:
        cid_map = df_src.set_index("complex_id")["source_label"].to_dict()
        df_oof["source_label"] = df_oof["complex_id"].map(cid_map).fillna("unknown")
    else:
        df_oof["source_label"] = df_src["source_label"].values

    # 3. Load source summary for usable sources
    summary_path = STAGE51_RESULTS_DIR / "stage51_source_summary.json"
    with open(summary_path, "r") as f:
        src_summary = json.load(f)
    usable_sources = src_summary["usable_sources"]

    print(f"Total development pool: {len(df_oof)} mutations from {df_oof['complex_id'].nunique()} complexes")
    print(f"Usable sources for LOSO: {usable_sources}")

    # 4. Build LOSO splits
    splits = []
    split_records = []

    for held_out_src in usable_sources:
        mask_heldout = df_oof["source_label"] == held_out_src
        mask_train = ~mask_heldout

        n_heldout = int(mask_heldout.sum())
        n_train = int(mask_train.sum())
        n_cplx_heldout = int(df_oof.loc[mask_heldout, "complex_id"].nunique())
        n_cplx_train = int(df_oof.loc[mask_train, "complex_id"].nunique())

        train_indices = df_oof.index[mask_train].tolist()
        heldout_indices = df_oof.index[mask_heldout].tolist()

        split = {
            "held_out_source": held_out_src,
            "n_heldout_mutations": n_heldout,
            "n_heldout_complexes": n_cplx_heldout,
            "n_train_mutations": n_train,
            "n_train_complexes": n_cplx_train,
            "train_indices": train_indices,
            "heldout_indices": heldout_indices,
            "heldout_sources_in_train": [s for s in usable_sources if s != held_out_src]
        }
        splits.append(split)

        split_records.append({
            "held_out_source": held_out_src,
            "n_heldout_mutations": n_heldout,
            "n_heldout_complexes": n_cplx_heldout,
            "n_train_mutations": n_train,
            "n_train_complexes": n_cplx_train,
            "fraction_heldout": n_heldout / len(df_oof)
        })

        print(f"\n  LOSO split [{held_out_src}]:")
        print(f"    Held-out: {n_heldout} mutations, {n_cplx_heldout} complexes")
        print(f"    Train:    {n_train} mutations, {n_cplx_train} complexes")

    # 5. Validate splits — verify no leakage
    print("\n[Validation] Checking for leakage in LOSO splits...")
    for split in splits:
        tr_set = set(split["train_indices"])
        ho_set = set(split["heldout_indices"])
        overlap = tr_set & ho_set
        assert len(overlap) == 0, (
            f"LEAKAGE in split [{split['held_out_source']}]: "
            f"{len(overlap)} overlapping indices"
        )
        assert len(tr_set) + len(ho_set) == len(df_oof), (
            f"Split [{split['held_out_source']}] does not cover all data: "
            f"{len(tr_set)+len(ho_set)} vs {len(df_oof)}"
        )
    print("[OK] All LOSO splits validated — no leakage detected.")

    # 6. Save splits (as JSON with full index lists)
    splits_out = {
        "n_splits": len(splits),
        "n_total_mutations": len(df_oof),
        "n_total_complexes": df_oof["complex_id"].nunique(),
        "usable_sources": usable_sources,
        "splits": splits
    }

    out_json = STAGE51_RESULTS_DIR / "stage51_source_heldout_splits.json"
    with open(out_json, "w") as f:
        json.dump(splits_out, f, indent=2)

    # 7. Save summary CSV
    df_split_summary = pd.DataFrame(split_records)
    out_csv = STAGE51_RESULTS_DIR / "stage51_source_heldout_summary.csv"
    df_split_summary.to_csv(out_csv, index=False)

    print(f"\n[OK] LOSO splits saved to: {out_json}")
    print(f"[OK] Split summary saved to: {out_csv}")
    print(f"\nTotal LOSO folds: {len(splits)}")
    print("=" * 80)
    return splits_out


if __name__ == "__main__":
    run_source_heldout_splits()
