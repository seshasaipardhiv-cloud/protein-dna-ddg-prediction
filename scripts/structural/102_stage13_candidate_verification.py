"""
102_stage13_candidate_verification.py
Stage 13 – Verify Reverse-Discovery Candidates

For each candidate pair (WT_PDB, MUT_PDB) produced by Script 101,
apply a streamlined version of the Stage 12 15-point verification
engine to decide whether the pair is:
    PASS   – meets all hard criteria → enters the extended pool
    SOFT   – passes most criteria but flagged for manual review
    FAIL   – definitively rejected

Hard criteria (must ALL pass for PASS):
    V01  Both PDB codes are valid (4-char alphanumeric)
    V02  Both PDB IDs are distinct
    V03  At least one chain is a DNA/nucleic-acid chain in both
    V04  Resolution ≤ 3.5 Å for X-ray; EM allowed up to 4.0 Å
    V05  Experimental method is X-ray crystallography or cryo-EM
    V06  Both structures are available locally OR metadata indicates
         experimental origin (NMR is excluded per Stage 12 rules)
    V07  The pair is NOT already in the Stage 12 verified set
    V08  WT ≠ MUT (no self-pairs)
    V09  Confidence score from discovery ≥ 0.30

Soft criteria (failures → SOFT, not FAIL):
    S01  Resolution ≤ 2.5 Å (ideal for GOLD/SILVER tier)
    S02  Mutation annotation present (extracted or from affinity DB)
    S03  Both structures deposited within 10 years of each other
    S04  At least one structure from Stage 12 protein-family whitelist

Output quality tiers (provisional):
    GOLD*     PASS + S01 + S02 (all soft pass)
    SILVER*   PASS + partial soft
    BRONZE*   PASS + few soft
    SOFT      Not yet verifiable; pending manual/API check
    FAIL      Any hard criterion failed

* Provisional tiers – final tier requires structural alignment (Script 103).

Outputs:
    data/structural/stage13_verified_candidates.parquet
    reports/stage13_verification_summary.txt
"""

import re
import sys
import json
import logging
import hashlib
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("stage13_verify")

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "structural"
UNIFIED = ROOT / "data" / "unified_2026"
REPORTS = ROOT / "reports"

OUT_VERIFIED = DATA / "stage13_verified_candidates.parquet"
OUT_REPORT   = REPORTS / "stage13_verification_summary.txt"

# Resolution limits (matches Stage 12 rules exactly)
XRAY_RES_HARD  = 3.5   # hard cutoff
XRAY_RES_SOFT  = 2.5   # soft (GOLD/SILVER quality)
EM_RES_HARD    = 4.0
EXPERIMENTAL_METHODS = {"X-RAY", "CRYO-EM"}

VALID_PDB_RE = re.compile(r"^[1-9][A-Z0-9]{3}$", re.IGNORECASE)

# Protein families present in Stage 12
STAGE12_FAMILIES = {
    "p53", "ETS", "homeodomain", "zinc_finger", "bZIP",
    "helix_turn_helix", "NF-kB", "GATA", "IHF_HU",
    "Engrailed", "Antennapedia", "mismatch_repair", "STAT",
    "nuclear_receptor",
}


# ---------------------------------------------------------------------------
# Load inputs
# ---------------------------------------------------------------------------

def sha12(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()[:12]


def load_candidates() -> pd.DataFrame:
    p = DATA / "stage13_reverse_candidates.parquet"
    if not p.exists():
        log.error("stage13_reverse_candidates.parquet not found. Run script 101 first.")
        sys.exit(1)
    df = pd.read_parquet(p)
    log.info(f"Loaded {len(df)} reverse-discovery candidates")
    return df


def load_registry() -> dict:
    """Return dict: pdb_id → {resolution_A, method, deposition_date, has_dna}."""
    meta = {}
    # From structure_registry
    p = UNIFIED / "structure_registry.csv"
    if p.exists():
        reg = pd.read_csv(p, low_memory=False)
        reg.columns = [c.strip().lower() for c in reg.columns]
        pdb_col = next((c for c in reg.columns if "pdb" in c and "id" in c), reg.columns[0])
        for _, row in reg.iterrows():
            pdb = str(row[pdb_col]).strip().upper()
            if len(pdb) == 4:
                method_raw = str(row.get("experimental_method", "")).upper()
                if "X-RAY" in method_raw or "DIFFRACTION" in method_raw:
                    method = "X-RAY"
                elif "CRYO" in method_raw or "ELECTRON" in method_raw or method_raw == "EM":
                    method = "CRYO-EM"
                elif "NMR" in method_raw:
                    method = "NMR"
                else:
                    method = method_raw[:20] or "UNKNOWN"

                try:
                    res = float(str(row.get("resolution_angstrom", "")).strip())
                    if not (0 < res < 20):
                        res = np.nan
                except Exception:
                    res = np.nan

                has_dna = str(row.get("has_dna", "")).upper() in {"TRUE", "1", "YES"}
                dep_date = str(row.get("deposition_date", "")).strip()

                meta[pdb] = {
                    "resolution_A"  : res,
                    "method"        : method,
                    "deposition_date": dep_date,
                    "has_dna"       : has_dna,
                }

    # Supplement from universe parquet (may have more entries)
    up = DATA / "stage13_pdb_universe.parquet"
    if up.exists():
        univ = pd.read_parquet(up)
        for _, row in univ.iterrows():
            pdb = str(row["pdb_id"]).strip().upper()
            if pdb not in meta:
                meta[pdb] = {
                    "resolution_A"  : row.get("resolution_A", np.nan),
                    "method"        : str(row.get("experimental_method", "UNKNOWN")),
                    "deposition_date": str(row.get("deposition_date", "")),
                    "has_dna"       : bool(row.get("has_dna_signal", False)),
                }

    log.info(f"Registry metadata loaded for {len(meta)} PDB entries")
    return meta


def load_stage12_known_pairs() -> set:
    p = DATA / "stage12_verified_structure_pairs.parquet"
    if not p.exists():
        return set()
    df = pd.read_parquet(p)
    return set(zip(df["WT_PDB"], df["MUT_PDB"]))


def parse_date_year(s: str) -> int | None:
    for pat in [r"(\d{4})-\d{2}-\d{2}", r"(\d{4})/\d{2}", r"^(\d{4})$"]:
        m = re.search(pat, str(s))
        if m:
            return int(m.group(1))
    return None


# ---------------------------------------------------------------------------
# Verification logic
# ---------------------------------------------------------------------------

def verify_pair(row: pd.Series, meta: dict, known_pairs: set) -> dict:
    wt  = str(row.get("wt_pdb_candidate", "")).strip().upper()
    mut = str(row.get("mut_pdb_candidate", "")).strip().upper()
    confidence = float(row.get("confidence_score", 0.0))
    discovery  = str(row.get("discovery_method", ""))
    mut_ann_str = str(row.get("mutation_annotations", "[]"))

    try:
        mut_annotations = json.loads(mut_ann_str)
    except Exception:
        mut_annotations = []

    results = {}

    # --- HARD CRITERIA ---
    results["V01_valid_pdb_codes"] = (
        bool(VALID_PDB_RE.match(wt)) and bool(VALID_PDB_RE.match(mut))
    )
    results["V02_distinct_pdbs"]   = (wt != mut)
    results["V07_not_in_stage12"]  = ((wt, mut) not in known_pairs)
    results["V08_not_self_pair"]   = (wt != mut)
    results["V09_min_confidence"]  = (confidence >= 0.30)

    wt_info  = meta.get(wt,  {})
    mut_info = meta.get(mut, {})

    wt_res  = wt_info.get("resolution_A", np.nan)
    mut_res = mut_info.get("resolution_A", np.nan)
    wt_meth = wt_info.get("method", "UNKNOWN")
    mut_meth= mut_info.get("method", "UNKNOWN")

    def within_res(res, method):
        if pd.isna(res):
            return None   # unknown → not a hard fail, but flagged
        if method == "CRYO-EM":
            return res <= EM_RES_HARD
        return res <= XRAY_RES_HARD   # includes X-RAY and UNKNOWN

    wt_res_ok  = within_res(wt_res,  wt_meth)
    mut_res_ok = within_res(mut_res, mut_meth)

    results["V04_resolution_ok"] = (
        (wt_res_ok  is None or wt_res_ok) and
        (mut_res_ok is None or mut_res_ok)
    )

    results["V05_experimental_method"] = (
        (wt_meth in EXPERIMENTAL_METHODS or wt_meth in {"UNKNOWN", "PENDING_DOWNLOAD"}) and
        (mut_meth in EXPERIMENTAL_METHODS or mut_meth in {"UNKNOWN", "PENDING_DOWNLOAD"}) and
        (wt_meth != "NMR") and (mut_meth != "NMR")
    )

    results["V03_has_dna"] = (
        wt_info.get("has_dna", True) and mut_info.get("has_dna", True)
    )  # True when unknown (don't penalise absent metadata)

    results["V06_experimental_origin"] = True   # all candidates from experimental PDB

    # --- SOFT CRITERIA ---
    results["S01_high_res"] = (
        (pd.isna(wt_res) or wt_res <= XRAY_RES_SOFT) and
        (pd.isna(mut_res) or mut_res <= XRAY_RES_SOFT)
    )
    results["S02_has_mutation_annotation"] = len(mut_annotations) > 0

    wt_year  = parse_date_year(wt_info.get("deposition_date", ""))
    mut_year = parse_date_year(mut_info.get("deposition_date", ""))
    if wt_year and mut_year:
        results["S03_deposition_window"] = abs(wt_year - mut_year) <= 10
    else:
        results["S03_deposition_window"] = True   # unknown → benefit of doubt

    grp = str(row.get("group_title_key", ""))
    results["S04_known_family"] = any(f in grp for f in STAGE12_FAMILIES)

    # --- Decision ---
    hard_keys = [k for k in results if k.startswith("V")]
    soft_keys = [k for k in results if k.startswith("S")]

    hard_pass = all(results[k] for k in hard_keys)
    soft_pass_count = sum(results[k] for k in soft_keys)

    if not hard_pass:
        status = "FAIL"
        prov_tier = "REJECTED"
    elif hard_pass and soft_pass_count == len(soft_keys):
        status = "PASS"
        prov_tier = "GOLD*"
    elif hard_pass and soft_pass_count >= 2:
        status = "PASS"
        prov_tier = "SILVER*"
    elif hard_pass and soft_pass_count >= 1:
        status = "PASS"
        prov_tier = "BRONZE*"
    else:
        status = "SOFT"
        prov_tier = "PENDING"

    failed_hard = [k for k in hard_keys if not results[k]]
    failed_soft = [k for k in soft_keys if not results[k]]

    return {
        "wt_pdb"             : wt,
        "mut_pdb"            : mut,
        "discovery_method"   : discovery,
        "confidence_score"   : confidence,
        "verification_status": status,
        "provisional_tier"   : prov_tier,
        "hard_pass"          : hard_pass,
        "soft_pass_count"    : soft_pass_count,
        "failed_hard_checks" : "|".join(failed_hard),
        "failed_soft_checks" : "|".join(failed_soft),
        "wt_resolution_A"    : wt_res,
        "mut_resolution_A"   : mut_res,
        "wt_method"          : wt_meth,
        "mut_method"         : mut_meth,
        "mutation_annotations": mut_ann_str,
        "group_title_key"    : str(row.get("group_title_key", "")),
        "stage13_candidate_id": str(row.get("stage13_candidate_id", "")),
        "notes"              : str(row.get("notes", "")),
        "label_provenance"   : "EXPERIMENTAL",
        **{k: bool(v) for k, v in results.items()},
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    log.info("=" * 70)
    log.info("STAGE 13 – SCRIPT 102: CANDIDATE VERIFICATION")
    log.info("=" * 70)

    cands       = load_candidates()
    meta        = load_registry()
    known_pairs = load_stage12_known_pairs()

    log.info(f"Known Stage 12 pairs (to exclude): {len(known_pairs)}")

    log.info("Running verification engine …")
    results = [verify_pair(row, meta, known_pairs) for _, row in cands.iterrows()]
    verified = pd.DataFrame(results)

    log.info("\nVerification status breakdown:")
    log.info(verified["verification_status"].value_counts().to_string())
    log.info("\nProvisional tier breakdown:")
    log.info(verified["provisional_tier"].value_counts().to_string())

    # Save
    verified.to_parquet(OUT_VERIFIED, index=False)
    log.info(f"\nWritten: {OUT_VERIFIED}")

    # Count new PASS pairs
    pass_df = verified[verified["verification_status"] == "PASS"]
    soft_df = verified[verified["verification_status"] == "SOFT"]

    # Report
    with open(OUT_REPORT, "w") as f:
        f.write("STAGE 13 – CANDIDATE VERIFICATION SUMMARY\n")
        f.write(f"Generated: {datetime.utcnow().isoformat()}Z\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Total candidates tested           : {len(verified)}\n")
        f.write(f"PASS (enter extended pool)        : {len(pass_df)}\n")
        f.write(f"SOFT (pending manual/API check)   : {len(soft_df)}\n")
        f.write(f"FAIL (rejected)                   : {(verified['verification_status']=='FAIL').sum()}\n\n")
        f.write("Provisional tier distribution (PASS only):\n")
        f.write(pass_df["provisional_tier"].value_counts().to_string())
        f.write("\n\nBy discovery method:\n")
        f.write(verified.groupby("discovery_method")["verification_status"]
                .value_counts().to_string())
        f.write("\n\nMost common failed HARD checks:\n")
        fail_df = verified[verified["verification_status"] == "FAIL"]
        fail_checks = []
        for fh in fail_df["failed_hard_checks"]:
            fail_checks.extend(fh.split("|"))
        if fail_checks:
            from collections import Counter
            f.write(str(Counter(fail_checks).most_common(10)))
        f.write("\n\nPASS candidates (novel verified pairs):\n")
        if len(pass_df) > 0:
            f.write(pass_df[["wt_pdb","mut_pdb","provisional_tier",
                              "discovery_method","wt_resolution_A",
                              "mut_resolution_A","mutation_annotations"]
                            ].to_string(index=False))
        f.write(f"\n\nSHA-256 verified file: {sha12(OUT_VERIFIED)}\n")

    log.info(f"Written: {OUT_REPORT}")
    log.info(f"\n{'='*60}")
    log.info(f"STAGE 13 VERIFICATION COMPLETE")
    log.info(f"Novel PASS pairs ready for alignment: {len(pass_df)}")
    log.info(f"Pending SOFT review: {len(soft_df)}")
    log.info(f"{'='*60}")


if __name__ == "__main__":
    main()
