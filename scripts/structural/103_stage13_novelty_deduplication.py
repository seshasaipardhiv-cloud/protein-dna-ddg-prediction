"""
103_stage13_novelty_deduplication.py
Stage 13 – Genuine Novelty Assessment & Deduplication

The 700 PASS candidates from Script 102 include combinatorial inflation
(multiple pairs covering the same underlying mutation) and pairs where
both PDBs are already in Stage 12 (just in an untested ordering).

This script performs:

    1. BIOLOGICAL DEDUPLICATION
         Collapse candidate pairs that cover the same underlying
         biological mutation (same protein, same mutation site, same
         amino acid substitution). Only the highest-quality pair per
         biological mutation is retained as the primary representative.

    2. NOVEL PDB DETECTION
         Flag pairs that introduce at least one PDB code not present
         in the Stage 12 baseline. Only these are genuine extensions.

    3. PREFIX-FAMILY INFLATION REMOVAL
         The B_prefix_family method generates large combinatorial sets.
         Retain only pairs where mutation_annotations is non-empty OR
         where one PDB is SEQADV-confirmed OR where the pair appears
         in an affinity database.

    4. QUALITY CONSOLIDATION
         Assign final Stage-13 tiers (GOLD*/SILVER*/BRONZE*) using
         the same rules as Stage 12 but with "*" suffix to indicate
         provisional status (pending structural alignment validation).

    5. EXTENDED POOL CONSTRUCTION
         Produce the combined Stage 12 + Stage 13 extended pool:
           - All 178 Stage 12 pairs (unchanged, FROZEN)
           - Novel PASS pairs from Stage 13 with ≥1 new PDB

Outputs:
    data/structural/stage13_novel_pairs.parquet
    data/structural/stage13_extended_pool.parquet
    reports/stage13_novelty_assessment.txt
"""

import re
import sys
import json
import logging
import hashlib
from pathlib import Path
from datetime import datetime
from collections import defaultdict

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("stage13_dedup")

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "structural"
REPORTS = ROOT / "reports"

OUT_NOVEL    = DATA / "stage13_novel_pairs.parquet"
OUT_EXTENDED = DATA / "stage13_extended_pool.parquet"
OUT_REPORT   = REPORTS / "stage13_novelty_assessment.txt"


def sha12(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()[:12]


def load_verified() -> pd.DataFrame:
    p = DATA / "stage13_verified_candidates.parquet"
    if not p.exists():
        log.error("stage13_verified_candidates.parquet not found. Run script 102 first.")
        sys.exit(1)
    df = pd.read_parquet(p)
    return df[df["verification_status"] == "PASS"].copy()


def load_stage12() -> pd.DataFrame:
    p = DATA / "stage12_verified_structure_pairs.parquet"
    if not p.exists():
        log.error("stage12_verified_structure_pairs.parquet not found.")
        sys.exit(1)
    return pd.read_parquet(p)


def load_seqadv_set() -> set:
    """Return set of MUT PDBs confirmed by SEQADV (from script 101 output)."""
    p = DATA / "stage13_reverse_candidates.parquet"
    if not p.exists():
        return set()
    df = pd.read_parquet(p)
    seqadv = df[df["discovery_method"] == "D_seqadv"]
    return set(seqadv["mut_pdb_candidate"].astype(str).str.upper())


def load_biokey_pdbs() -> set:
    """PDBs confirmed via affinity-database cross-reference."""
    p = DATA / "stage13_reverse_candidates.parquet"
    if not p.exists():
        return set()
    df = pd.read_parquet(p)
    bio = df[df["discovery_method"] == "C_biokey_affinity"]
    pdbs = set(bio["mut_pdb_candidate"].astype(str).str.upper())
    pdbs |= set(bio["wt_pdb_candidate"].astype(str).str.upper())
    return pdbs


def extract_mut_codes(ann_str: str) -> list[dict]:
    try:
        return json.loads(ann_str)
    except Exception:
        return []


def make_bio_key(row: pd.Series) -> str:
    """
    Generate a biological mutation key from whatever annotation is available.
    Falls back to (wt_pdb, mut_pdb) if no mutation annotation.
    """
    codes = extract_mut_codes(str(row.get("mutation_annotations", "[]")))
    if codes:
        c = codes[0]
        wt_aa  = c.get("wt_aa", "?")
        pos    = str(c.get("position", "?"))
        mut_aa = c.get("mut_aa", "?")
        return f"{wt_aa}{pos}{mut_aa}"
    # Fallback: use the group key which often encodes the mutation
    grp = str(row.get("group_title_key", ""))
    if grp.startswith("prefix:") or grp.startswith("seqadv:"):
        return f"pair_{row['wt_pdb']}_{row['mut_pdb']}"
    return grp   # bio-key or family


def is_confirmedly_novel(row: pd.Series, known_pdbs: set,
                          seqadv_pdbs: set, biokey_pdbs: set) -> bool:
    """
    Return True only if this pair introduces a PDB genuinely not in Stage 12
    AND the novel PDB has independent support beyond prefix-family alone.
    """
    wt = row["wt_pdb"]
    mut = row["mut_pdb"]
    method = row["discovery_method"]

    wt_novel  = wt  not in known_pdbs
    mut_novel = mut not in known_pdbs

    if not (wt_novel or mut_novel):
        # Both already in Stage 12; this is a new ordering, not a new PDB
        return False

    # Prefix-family alone is low-evidence; require corroboration
    if method == "B_prefix_family":
        # Accept only if the novel PDB is also confirmed by SEQADV or affinity
        novel_pdb = wt if wt_novel else mut
        return (novel_pdb in seqadv_pdbs or novel_pdb in biokey_pdbs)

    return True   # SEQADV or biokey_affinity directly = accepted


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    log.info("=" * 70)
    log.info("STAGE 13 – SCRIPT 103: NOVELTY DEDUPLICATION")
    log.info("=" * 70)

    pass_df    = load_verified()
    s12        = load_stage12()
    seqadv_set = load_seqadv_set()
    biokey_set = load_biokey_pdbs()

    log.info(f"PASS candidates entering deduplication: {len(pass_df)}")

    known_pdbs = set(s12["WT_PDB"]) | set(s12["MUT_PDB"])
    known_pairs = set(zip(s12["WT_PDB"], s12["MUT_PDB"]))

    # -----------------------------------------------------------------------
    # Step 1: Novel-PDB flag
    # -----------------------------------------------------------------------
    pass_df["has_novel_pdb"] = pass_df.apply(
        lambda r: r["wt_pdb"] not in known_pdbs or r["mut_pdb"] not in known_pdbs,
        axis=1,
    )
    pass_df["is_genuinely_novel"] = pass_df.apply(
        lambda r: is_confirmedly_novel(r, known_pdbs, seqadv_set, biokey_set),
        axis=1,
    )

    log.info(f"  Has novel PDB:       {pass_df['has_novel_pdb'].sum()}")
    log.info(f"  Genuinely novel:     {pass_df['is_genuinely_novel'].sum()}")

    novel_df = pass_df[pass_df["is_genuinely_novel"]].copy()

    # -----------------------------------------------------------------------
    # Step 2: Biological deduplication within novel set
    # -----------------------------------------------------------------------
    novel_df["bio_key"] = novel_df.apply(make_bio_key, axis=1)

    # Sort by confidence desc, then resolution asc
    novel_df["res_sum"] = (
        novel_df["wt_resolution_A"].fillna(3.5) +
        novel_df["mut_resolution_A"].fillna(3.5)
    )
    novel_df = novel_df.sort_values(
        ["bio_key", "confidence_score", "res_sum"],
        ascending=[True, False, True],
    )

    # Keep best pair per bio_key
    best = novel_df.drop_duplicates(subset="bio_key", keep="first")
    log.info(f"  After bio-dedup:     {len(best)} unique biological mutation candidates")

    # -----------------------------------------------------------------------
    # Step 3: Assign final provisional tier
    # -----------------------------------------------------------------------
    def assign_tier(row):
        res_wt  = row.get("wt_resolution_A", np.nan)
        res_mut = row.get("mut_resolution_A", np.nan)
        has_mut = len(extract_mut_codes(str(row.get("mutation_annotations", "[]")))) > 0
        conf    = row.get("confidence_score", 0.0)

        best_res = max(
            x for x in [res_wt, res_mut] if not pd.isna(x)
        ) if any(not pd.isna(x) for x in [res_wt, res_mut]) else 99.0

        if has_mut and best_res <= 2.5 and conf >= 0.60:
            return "GOLD*"
        if best_res <= 3.0 and conf >= 0.50:
            return "SILVER*"
        if best_res <= 3.5:
            return "BRONZE*"
        return "PENDING"

    best["provisional_tier_final"] = best.apply(assign_tier, axis=1)

    log.info("\nProvisional tier distribution:")
    log.info(best["provisional_tier_final"].value_counts().to_string())

    # -----------------------------------------------------------------------
    # Step 4: Build extended pool = Stage 12 (FROZEN) + Stage 13 PASS
    # -----------------------------------------------------------------------

    # Stage 12 columns we care about
    s12_cols = ["pair_id", "WT_PDB", "MUT_PDB", "mutation_string",
                "mutation_position", "mutation_original_residue",
                "mutation_new_residue", "WT_resolution", "MUT_resolution",
                "quality_tier", "biological_mutation_key"]
    s12_for_pool = s12[s12_cols].drop_duplicates().copy()
    s12_for_pool["pool_source"]     = "STAGE_12_FROZEN"
    s12_for_pool["label_provenance"]= "EXPERIMENTAL"
    s12_for_pool["is_novel_stage13"]= False
    s12_for_pool["stage13_tier"]    = ""

    # Stage 13 in pool format
    s13_rows = []
    for i, row in best.iterrows():
        codes = extract_mut_codes(str(row.get("mutation_annotations", "[]")))
        if codes:
            c = codes[0]
            wt_aa, pos, mut_aa = c.get("wt_aa",""), c.get("position",""), c.get("mut_aa","")
            mut_str = f"{wt_aa}{pos}{mut_aa}" if pos else ""
        else:
            mut_str = ""
            wt_aa = mut_aa = ""
            pos = np.nan

        s13_rows.append({
            "pair_id"                   : f"S13_{row.get('stage13_candidate_id',i)}",
            "WT_PDB"                    : row["wt_pdb"],
            "MUT_PDB"                   : row["mut_pdb"],
            "mutation_string"           : mut_str,
            "mutation_position"         : pos,
            "mutation_original_residue" : wt_aa,
            "mutation_new_residue"      : mut_aa,
            "WT_resolution"             : row.get("wt_resolution_A", np.nan),
            "MUT_resolution"            : row.get("mut_resolution_A", np.nan),
            "quality_tier"              : row["provisional_tier_final"],
            "biological_mutation_key"   : row["bio_key"],
            "pool_source"               : "STAGE_13_NOVEL",
            "label_provenance"          : "EXPERIMENTAL",
            "is_novel_stage13"          : True,
            "stage13_tier"              : row["provisional_tier_final"],
            "discovery_method"          : row["discovery_method"],
            "confidence_score"          : row["confidence_score"],
        })

    s13_for_pool = pd.DataFrame(s13_rows)

    # Align columns
    all_cols = sorted(set(s12_for_pool.columns) | set(s13_for_pool.columns))
    for col in all_cols:
        if col not in s12_for_pool.columns:
            s12_for_pool[col] = np.nan
        if col not in s13_for_pool.columns:
            s13_for_pool[col] = np.nan

    extended = pd.concat(
        [s12_for_pool[all_cols], s13_for_pool[all_cols]],
        ignore_index=True,
    )

    # Fix mixed-type columns that pyarrow can't serialize
    for col in ["mutation_position"]:
        if col in extended.columns:
            extended[col] = pd.to_numeric(extended[col], errors="coerce")

    log.info(f"\nExtended pool size: {len(extended)}")
    log.info(f"  Stage 12 (frozen): {(extended['pool_source']=='STAGE_12_FROZEN').sum()}")
    log.info(f"  Stage 13 (novel):  {(extended['pool_source']=='STAGE_13_NOVEL').sum()}")

    # Save
    best.to_parquet(OUT_NOVEL, index=False)
    log.info(f"\nWritten: {OUT_NOVEL}")

    extended.to_parquet(OUT_EXTENDED, index=False)
    log.info(f"Written: {OUT_EXTENDED}")

    # Report
    with open(OUT_REPORT, "w") as f:
        f.write("STAGE 13 – NOVELTY ASSESSMENT REPORT\n")
        f.write(f"Generated: {datetime.utcnow().isoformat()}Z\n")
        f.write("=" * 60 + "\n\n")
        f.write("STAGE 12 FROZEN BASELINE\n")
        f.write("-" * 40 + "\n")
        f.write(f"  Total pairs   : {len(s12[['WT_PDB','MUT_PDB']].drop_duplicates())}\n")
        f.write(f"  Unique PDBs   : {len(known_pdbs)}\n")
        f.write(f"  Quality tiers : {s12['quality_tier'].value_counts().to_dict()}\n\n")
        f.write("STAGE 13 NOVEL CANDIDATES\n")
        f.write("-" * 40 + "\n")
        f.write(f"  PASS candidates (raw)          : {len(pass_df)}\n")
        f.write(f"  With ≥1 novel PDB              : {pass_df['has_novel_pdb'].sum()}\n")
        f.write(f"  Genuinely novel (corroborated) : {pass_df['is_genuinely_novel'].sum()}\n")
        f.write(f"  After bio-deduplication        : {len(best)}\n\n")
        f.write("  Provisional tier breakdown:\n")
        f.write(best["provisional_tier_final"].value_counts().to_string())
        f.write("\n\n  By discovery method:\n")
        f.write(best["discovery_method"].value_counts().to_string())
        f.write("\n\nEXTENDED POOL (Stage 12 + Stage 13)\n")
        f.write("-" * 40 + "\n")
        f.write(f"  Total entries          : {len(extended)}\n")
        f.write(f"  Stage 12 frozen        : {(extended['pool_source']=='STAGE_12_FROZEN').sum()}\n")
        f.write(f"  Stage 13 novel         : {(extended['pool_source']=='STAGE_13_NOVEL').sum()}\n")
        f.write("\nNOVEL PAIRS DETAIL:\n")
        if len(best) > 0:
            display = best[["wt_pdb","mut_pdb","provisional_tier_final",
                            "discovery_method","confidence_score",
                            "wt_resolution_A","mut_resolution_A","bio_key"]].copy()
            f.write(display.to_string(index=False))
        f.write(f"\n\nSHA-256 novel file   : {sha12(OUT_NOVEL)}\n")
        f.write(f"SHA-256 extended pool: {sha12(OUT_EXTENDED)}\n")

    log.info(f"Written: {OUT_REPORT}")
    log.info("\n" + "=" * 60)
    log.info("STAGE 13 NOVELTY DEDUPLICATION COMPLETE")
    log.info(f"  → {len(best)} genuine novel candidate pairs identified")
    log.info(f"  → Extended pool: {len(extended)} total entries")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
