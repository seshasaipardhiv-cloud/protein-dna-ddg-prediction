"""
Stage 51 - Step 02: Build Source Groups
Identifies distinct measurement/source cohorts in the training/development pool.

Scientific context:
    Stage 48-50 established that amplitude mismatch (beta_dev ~ 2.5 vs beta_bm ~ 0.25)
    is tied to source-specific residual structure rather than structural or domain features.
    Stage 51 hypothesis: transport operators learned from repeated source-held-out
    simulations may generalize to the benchmark (a completely unseen source).

This step:
    1. Loads the expanded training pool metadata (has 'source' and 'pdb_id' columns)
    2. Identifies source groupings with at least MIN_SOURCE_SIZE mutations
    3. If fewer than MIN_SOURCES_FOR_CV raw sources exist, creates synthetic sub-groups
       by partitioning the dominant source (NABE) by PDB complex identifier
    4. Saves source group assignments indexed to the Stage47 OOF frame

Outputs:
  - results/stage51/stage51_source_groups.csv
  - results/stage51/stage51_source_summary.json
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage51 import STAGE51_RESULTS_DIR

MIN_SOURCE_SIZE = 20       # minimum mutations per group to be a held-out target
MIN_SOURCES_FOR_CV = 3    # need at least this many usable source groups
N_SYNTHETIC_SPLITS = 4    # sub-groups from dominant source when raw count is too low


def run_build_source_groups():
    print("=" * 80)
    print("STAGE 51 - STEP 02: BUILD SOURCE GROUPS")
    print("=" * 80)

    STAGE51_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load development pool metadata
    meta_path = PROJECT_ROOT / "data" / "expanded" / "expanded_train_pool.csv"
    assert meta_path.exists(), f"Missing training pool metadata: {meta_path}"
    df_meta = pd.read_csv(meta_path)

    print(f"Training pool loaded: {len(df_meta)} mutations, columns: {list(df_meta.columns)}")

    # Confirm key columns exist
    assert "source" in df_meta.columns, f"'source' column missing. Got: {list(df_meta.columns)}"
    assert "pdb_id" in df_meta.columns, f"'pdb_id' column missing. Got: {list(df_meta.columns)}"

    source_col = "source"
    pdb_col    = "pdb_id"

    # 2. Raw source counts
    source_counts = df_meta[source_col].value_counts()
    print(f"\nRaw source group counts ({len(source_counts)} distinct sources):")
    for src, cnt in source_counts.items():
        tag = " [USABLE]" if cnt >= MIN_SOURCE_SIZE else " [too small]"
        print(f"  {src}: {cnt} mutations{tag}")

    usable_raw = source_counts[source_counts >= MIN_SOURCE_SIZE].index.tolist()
    print(f"\nUsable raw sources (>={MIN_SOURCE_SIZE} mutations): {len(usable_raw)}")

    # 3. If fewer than MIN_SOURCES_FOR_CV, split the largest source by pdb_id
    need_synthetic = len(usable_raw) < MIN_SOURCES_FOR_CV

    if need_synthetic:
        print(f"\nOnly {len(usable_raw)} raw sources — creating synthetic sub-groups from PDB IDs.")
        dominant_src = source_counts.index[0]   # NABE (875 mutations)

        # Assign each unique pdb_id within dominant source to one of N_SYNTHETIC_SPLITS groups
        pdb_ids_dominant = sorted(df_meta.loc[df_meta[source_col] == dominant_src, pdb_col].unique())
        np.random.seed(42)
        shuffled = np.random.permutation(len(pdb_ids_dominant))
        gsz = max(1, len(pdb_ids_dominant) // N_SYNTHETIC_SPLITS)

        pdb_to_grp = {}
        for i, pdb_idx in enumerate(shuffled):
            grp = min(i // gsz, N_SYNTHETIC_SPLITS - 1)
            pdb_to_grp[pdb_ids_dominant[pdb_idx]] = f"{dominant_src}_grp{grp}"

        # Apply labels
        labels = []
        for _, row in df_meta.iterrows():
            if row[source_col] == dominant_src:
                labels.append(pdb_to_grp.get(row[pdb_col], f"{dominant_src}_grp0"))
            elif row[source_col] in usable_raw:
                labels.append(str(row[source_col]))
            else:
                labels.append("other_small")
        df_meta["source_label"] = labels

    else:
        df_meta["source_label"] = df_meta[source_col].astype(str)
        df_meta.loc[~df_meta[source_col].isin(usable_raw), "source_label"] = "other_small"

    print(f"\nFinal source labels in metadata ({df_meta['source_label'].nunique()} unique):")
    for lbl, cnt in df_meta["source_label"].value_counts().items():
        print(f"  {lbl}: {cnt}")

    # 4. Load Stage 47 OOF predictions (the actual dev pool we will use)
    oof_path = PROJECT_ROOT / "results" / "stage47" / "stage47_oof_predictions.csv"
    assert oof_path.exists(), f"Missing S47 OOF file: {oof_path}"
    df_oof = pd.read_csv(oof_path)
    print(f"\nStage47 OOF pool: {len(df_oof)} mutations, {df_oof['complex_id'].nunique()} complexes")

    # 5. Map source_label to OOF via pdb_id <-> complex_id
    #    In the metadata, pdb_id = e.g. "10MH"; complex_id in OOF also = e.g. "10MH"
    pdb_to_label = df_meta.groupby(pdb_col)["source_label"].first().to_dict()
    df_oof["source_label"] = df_oof["complex_id"].map(pdb_to_label).fillna("unknown")

    unmapped = (df_oof["source_label"] == "unknown").sum()
    if unmapped > 0:
        print(f"WARNING: {unmapped} OOF rows have unmapped source_label (complex_id not in meta).")

    # 6. Summarize OOF source distribution
    oof_counts = df_oof["source_label"].value_counts()
    print("\nSource distribution in OOF development pool:")
    for src, cnt in oof_counts.items():
        print(f"  {src}: {cnt} mutations")

    usable_oof = oof_counts[oof_counts >= MIN_SOURCE_SIZE].index.tolist()
    print(f"\nUsable source groups for LOSO (>={MIN_SOURCE_SIZE}): {len(usable_oof)}")
    for s in usable_oof:
        print(f"  - {s} ({oof_counts[s]} mutations)")

    # 7. Save
    out_csv = STAGE51_RESULTS_DIR / "stage51_source_groups.csv"
    df_oof[["complex_id", "fold", "source_label"]].to_csv(out_csv, index=True)

    summary = {
        "n_oof_mutations": int(len(df_oof)),
        "n_complexes": int(df_oof["complex_id"].nunique()),
        "source_col_used": source_col,
        "pdb_col_used": pdb_col,
        "n_raw_sources": int(len(source_counts)),
        "n_usable_raw_sources": len(usable_raw),
        "synthetic_sub_groups_created": need_synthetic,
        "n_synthetic_splits": N_SYNTHETIC_SPLITS if need_synthetic else 0,
        "n_usable_sources": len(usable_oof),
        "usable_sources": usable_oof,
        "source_sizes_oof": {k: int(v) for k, v in oof_counts.items()},
        "feasibility": (
            "FEASIBLE" if len(usable_oof) >= MIN_SOURCES_FOR_CV
            else f"MARGINAL — only {len(usable_oof)} groups (need {MIN_SOURCES_FOR_CV})"
        )
    }

    out_json = STAGE51_RESULTS_DIR / "stage51_source_summary.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[OK] Source groups saved to: {out_csv}")
    print(f"[OK] Summary saved to: {out_json}")
    print(f"\nFeasibility: {summary['feasibility']}")
    print("=" * 80)
    return summary


if __name__ == "__main__":
    run_build_source_groups()
