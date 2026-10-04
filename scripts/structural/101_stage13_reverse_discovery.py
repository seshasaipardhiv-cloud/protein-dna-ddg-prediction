"""
101_stage13_reverse_discovery.py
Stage 13 – Reverse Discovery: Find WT↔MUT Protein-DNA Pairs

Objective:
    For every PDB in the Stage 13 universe, determine whether it could
    be a WT or MUT counterpart to another PDB already known or yet to
    be discovered.

Strategy:
    A. Title & REMARK-based grouping
         Group PDB entries that share the same protein name / gene keyword
         (from structure_registry titles). Within each group, look for
         entries that differ only in a single-point mutation description
         ("mutant", "Y99A", etc.).

    B. SEQADV / DBREF extraction (header-level)
         Parse SEQADV records embedded in PDB-format HEADER fields (if
         available locally). SEQADV flags engineered mutations vs the
         canonical UniProt sequence.

    C. PDB-identifier pattern families
         Protein-DNA structures deposited from the same lab/crystal series
         often share the first two characters of the PDB code. Use this
         heuristic to triage candidates for manual verification.

    D. Cross-reference with affinity databases
         Any PDB entry mentioned in ProNAB, SAMPDI, PDA-MutPred, PEMPNI
         tables is likely part of a WT/MUT series – cross-link these.

    E. Biological-key reverse map
         For each known pair (WT_PDB, MUT_PDB, mutation) in Stage 12,
         search the universe for additional MUT structures at the same
         protein + position that were missed.

Outputs:
    data/structural/stage13_reverse_candidates.parquet
    reports/stage13_reverse_discovery_summary.txt

RULES (hard):
    - Do NOT lower quality thresholds from Stage 12.
    - Do NOT manufacture or hallucinate PDB codes.
    - Only include pairs where BOTH structures are real, distinct PDB entries.
    - label_provenance MUST remain EXPERIMENTAL for all outputs.
    - Computational structures stay out.
"""

import re
import sys
import json
import logging
import hashlib
from pathlib import Path
from datetime import datetime
from itertools import combinations

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("stage13_reverse")

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "structural"
UNIFIED = ROOT / "data" / "unified_2026"
REPORTS = ROOT / "reports"

OUT_CANDS = DATA / "stage13_reverse_candidates.parquet"
OUT_REPORT = REPORTS / "stage13_reverse_discovery_summary.txt"

# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

ONE_LETTER_AA = set("ACDEFGHIKLMNPQRSTVWY")

MUT_PATTERN = re.compile(
    r"\b([A-Z])(\d{1,4})([A-Z])\b"   # e.g. Y99A, R190Q, K233E
)

MUTANT_KEYWORDS = re.compile(
    r"\b(mutant|mutation|variant|substitut|mut\b|double.?mut|"
    r"triple.?mut|point.?mut)\b",
    re.IGNORECASE,
)

PROTEIN_DNA_KEYWORDS = re.compile(
    r"\b(dna|nucleic|duplex|double.?strand|b.?dna|a.?dna|"
    r"promoter|operator|binding|recognition|zinc.?finger|"
    r"homeodomain|helix.?turn.?helix)\b",
    re.IGNORECASE,
)


def sha12(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()[:12]


def extract_mutation_annotations(title: str) -> list[dict]:
    """Pull explicit mutation codes from a PDB title string."""
    hits = []
    for m in MUT_PATTERN.finditer(title.upper()):
        wt, pos, mut = m.group(1), int(m.group(2)), m.group(3)
        if wt in ONE_LETTER_AA and mut in ONE_LETTER_AA and wt != mut:
            hits.append({"wt_aa": wt, "position": pos, "mut_aa": mut,
                         "annotation_source": "title_regex"})
    return hits


def normalise_title(title: str) -> str:
    """Strip mutation info for grouping by protein identity."""
    t = str(title).upper()
    t = MUT_PATTERN.sub("", t)
    t = MUTANT_KEYWORDS.sub("", t)
    t = re.sub(r"\W+", " ", t).strip()
    return t


# ---------------------------------------------------------------------------
# Load universe
# ---------------------------------------------------------------------------

def load_universe() -> pd.DataFrame:
    path = DATA / "stage13_pdb_universe.parquet"
    if not path.exists():
        log.error("stage13_pdb_universe.parquet not found. Run script 100 first.")
        sys.exit(1)
    univ = pd.read_parquet(path)
    log.info(f"Universe loaded: {len(univ)} PDB entries")
    return univ


def load_stage12_known() -> pd.DataFrame:
    path = DATA / "stage12_verified_structure_pairs.parquet"
    if not path.exists():
        log.error("stage12_verified_structure_pairs.parquet not found.")
        sys.exit(1)
    df = pd.read_parquet(path)
    log.info(f"Stage 12 known pairs: {len(df)} rows, {df[['WT_PDB','MUT_PDB']].drop_duplicates().shape[0]} unique pairs")
    return df


def load_registry() -> pd.DataFrame:
    path = UNIFIED / "structure_registry.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, low_memory=False)
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def load_affinity_databases() -> pd.DataFrame:
    """Pull PDB mentions from all Stage 12 affinity tables."""
    frames = []
    for fname in [
        "stage12_affinity_records.parquet",
        "stage12_master_dataset.parquet",
    ]:
        p = DATA / fname
        if p.exists():
            df = pd.read_parquet(p)
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Discovery Module A: Title-based grouping
# ---------------------------------------------------------------------------

def discover_title_groups(univ: pd.DataFrame, reg: pd.DataFrame) -> list[dict]:
    """
    Group PDB entries by normalised title. Within each group, any entry
    that carries a mutation annotation is a candidate MUT; others are
    candidate WTs.
    """
    candidates = []
    if reg.empty:
        log.warning("Registry empty – skipping title-group discovery")
        return candidates

    title_col = next((c for c in reg.columns if "title" in c or "name" in c
                      and "struct" not in c), None)
    if title_col is None:
        title_col = next((c for c in reg.columns if "title" in c), None)
    if title_col is None:
        log.warning(f"No title column in registry. Columns: {list(reg.columns)}")
        return candidates

    pdb_col = next((c for c in reg.columns if "pdb" in c and "id" in c), reg.columns[0])

    # Build title index
    reg_sub = reg[[pdb_col, title_col]].dropna(subset=[title_col]).copy()
    reg_sub["pdb"] = reg_sub[pdb_col].astype(str).str.strip().str.upper()
    reg_sub["title"] = reg_sub[title_col].astype(str)
    reg_sub["norm_title"] = reg_sub["title"].apply(normalise_title)
    reg_sub["has_mut_keyword"] = reg_sub["title"].apply(
        lambda t: bool(MUTANT_KEYWORDS.search(t))
    )
    reg_sub["has_dna_keyword"] = reg_sub["title"].apply(
        lambda t: bool(PROTEIN_DNA_KEYWORDS.search(t))
    )
    reg_sub["mutation_codes"] = reg_sub["title"].apply(extract_mutation_annotations)

    # Restrict to protein-DNA entries
    dna_pdbs = set(univ[univ["has_dna_signal"] == True]["pdb_id"])
    reg_sub = reg_sub[reg_sub["pdb"].isin(dna_pdbs)].copy()
    log.info(f"  Title-group discovery: {len(reg_sub)} protein-DNA registry entries")

    # Group by normalised title (at least 4 words to be meaningful)
    reg_sub["title_key"] = reg_sub["norm_title"].apply(
        lambda t: " ".join(t.split()[:6])   # first 6 words as group key
    )
    groups = reg_sub.groupby("title_key")

    n_pairs_found = 0
    for title_key, grp in groups:
        if len(grp) < 2:
            continue
        wt_rows  = grp[~grp["has_mut_keyword"]]
        mut_rows = grp[grp["has_mut_keyword"]]

        if wt_rows.empty or mut_rows.empty:
            # All have mutation keywords → every possible pair is candidate
            pairs = list(combinations(grp["pdb"].tolist(), 2))
        else:
            pairs = [(w, m) for w in wt_rows["pdb"] for m in mut_rows["pdb"]]

        for (pdb_a, pdb_b) in pairs:
            if pdb_a == pdb_b:
                continue
            # Extract mutation code from MUT title if possible
            mut_entry = mut_rows[mut_rows["pdb"] == pdb_b] if not mut_rows.empty else grp[grp["pdb"] == pdb_b]
            codes = mut_entry["mutation_codes"].iloc[0] if len(mut_entry) > 0 else []

            candidates.append({
                "candidate_source"      : "title_group",
                "discovery_method"      : "A_title_grouping",
                "wt_pdb_candidate"      : pdb_a,
                "mut_pdb_candidate"     : pdb_b,
                "group_title_key"       : title_key,
                "mutation_annotations"  : json.dumps(codes),
                "confidence_score"      : 0.5 if not codes else 0.7,
                "notes"                 : f"Normalised title group: '{title_key}'",
            })
            n_pairs_found += 1

    log.info(f"  Title-group discovery: {n_pairs_found} candidate pairs found")
    return candidates


# ---------------------------------------------------------------------------
# Discovery Module B: PDB-prefix family grouping
# ---------------------------------------------------------------------------

def discover_prefix_families(univ: pd.DataFrame, known12: pd.DataFrame) -> list[dict]:
    """
    PDBs from the same crystal series often share the first 2-3 chars.
    For each prefix group with ≥ 2 entries (one of which is already
    known), flag the others as expansion candidates.
    """
    candidates = []
    known_wt  = set(known12["WT_PDB"].unique())
    known_mut = set(known12["MUT_PDB"].unique())
    known_all = known_wt | known_mut

    dna_pdbs = univ[univ["has_dna_signal"] == True]["pdb_id"].tolist()

    from collections import defaultdict
    prefix_map = defaultdict(list)
    for pdb in dna_pdbs:
        prefix_map[pdb[:2]].append(pdb)

    for prefix, members in prefix_map.items():
        if len(members) < 2:
            continue
        in_known  = [p for p in members if p in known_all]
        not_known = [p for p in members if p not in known_all]
        if not in_known or not not_known:
            continue

        for kp in in_known:
            is_wt = kp in known_wt
            for np_ in not_known:
                candidates.append({
                    "candidate_source"      : "prefix_family",
                    "discovery_method"      : "B_prefix_family",
                    "wt_pdb_candidate"      : kp if is_wt else np_,
                    "mut_pdb_candidate"     : np_ if is_wt else kp,
                    "group_title_key"       : f"prefix:{prefix}",
                    "mutation_annotations"  : "[]",
                    "confidence_score"      : 0.3,
                    "notes"                 : f"PDB prefix family '{prefix}'; anchor={kp}",
                })

    log.info(f"  Prefix-family discovery: {len(candidates)} candidate pairs found")
    return candidates


# ---------------------------------------------------------------------------
# Discovery Module C: Biological-key reverse map
# ---------------------------------------------------------------------------

def discover_biokey_expansion(univ: pd.DataFrame, known12: pd.DataFrame,
                               affinity: pd.DataFrame) -> list[dict]:
    """
    For each known (protein, position, mutation) tuple in Stage 12,
    look for additional MUT structures in the universe and affinity tables
    that cover the same mutation but weren't in Stage 12.
    """
    candidates = []
    known_pdb_pairs = set(zip(known12["WT_PDB"], known12["MUT_PDB"]))
    known_mut_pdbs  = set(known12["MUT_PDB"].unique())

    # Build bio-key index from Stage 12
    biokeys = known12[["WT_PDB", "mutation_string", "mutation_position",
                        "mutation_original_residue", "mutation_new_residue",
                        "biological_mutation_key"]].drop_duplicates()

    # Find PDB codes in affinity tables
    aff_pdbs = set()
    for col in ["WT_PDB", "MUT_PDB", "wt_pdb", "mut_pdb", "pdb_id", "pdb"]:
        if col in affinity.columns:
            aff_pdbs.update(
                str(v).strip().upper()
                for v in affinity[col].dropna().unique()
                if len(str(v).strip()) == 4
            )

    universe_pdbs = set(univ["pdb_id"])
    new_pdbs = (aff_pdbs | universe_pdbs) - known_mut_pdbs

    # For each bio-key, any PDB in new_pdbs that mentions the same protein
    # (can't tell without sequence; log as low-confidence candidates)
    for _, bk in biokeys.iterrows():
        wt_pdb = bk["WT_PDB"]
        mut_str = bk["mutation_string"]
        pos = bk["mutation_position"]
        wt_aa = bk["mutation_original_residue"]
        mut_aa = bk["mutation_new_residue"]

        # Look for explicit mutation codes in affinity tables
        if not affinity.empty:
            for col_m in ["mutation_string", "mutation", "mut_string",
                          "mutation_str", "Mutation"]:
                if col_m not in affinity.columns:
                    continue
                aff_sub = affinity[
                    affinity[col_m].astype(str).str.upper() == mut_str.upper()
                ]
                for _, ar in aff_sub.iterrows():
                    for pc in ["WT_PDB", "MUT_PDB", "wt_pdb", "mut_pdb", "pdb_id"]:
                        if pc in ar.index:
                            cand_pdb = str(ar[pc]).strip().upper()
                            if (len(cand_pdb) == 4
                                    and cand_pdb != wt_pdb
                                    and (wt_pdb, cand_pdb) not in known_pdb_pairs):
                                candidates.append({
                                    "candidate_source"     : "biokey_expansion",
                                    "discovery_method"     : "C_biokey_affinity",
                                    "wt_pdb_candidate"     : wt_pdb,
                                    "mut_pdb_candidate"    : cand_pdb,
                                    "group_title_key"      : bk["biological_mutation_key"],
                                    "mutation_annotations" : json.dumps([{
                                        "wt_aa": wt_aa, "position": int(pos) if pd.notna(pos) else None,
                                        "mut_aa": mut_aa, "annotation_source": "biokey_affinity"
                                    }]),
                                    "confidence_score"     : 0.65,
                                    "notes"                : f"Affinity DB PDB for mutation {mut_str} of WT {wt_pdb}",
                                })

    log.info(f"  Bio-key expansion discovery: {len(candidates)} candidate pairs found")
    return candidates


# ---------------------------------------------------------------------------
# Discovery Module D: SEQADV / REMARK note parsing
# ---------------------------------------------------------------------------

def discover_from_seqadv(univ: pd.DataFrame, known12: pd.DataFrame) -> list[dict]:
    """
    Look for local PDB/CIF files with SEQADV records that flag
    engineered mutations relative to the canonical sequence.
    Only parses files that already exist locally in the data directory.
    """
    candidates = []
    pdb_dirs = [
        ROOT / "data" / "pdb",
        ROOT / "data" / "structures",
        ROOT / "data" / "raw" / "pdb",
        ROOT / "structures",
    ]

    known_wt  = set(known12["WT_PDB"].unique())
    known_mut = set(known12["MUT_PDB"].unique())
    known_all = known_wt | known_mut

    seqadv_re = re.compile(
        r"^SEQADV\s+\S+\s+(\S{3})\s+(\S+)\s+(\d+)\s+\S+\s+\S+\s+\S+\s+\S+\s+(\S+)",
        re.MULTILINE,
    )

    ENGINEERED_FLAGS = {"ENGINEERED", "MUTATION", "VARIANT", "MODIFIED", "CLONING"}

    n_parsed = 0
    for pdb_dir in pdb_dirs:
        if not pdb_dir.exists():
            continue
        for pdb_file in pdb_dir.glob("**/*.pdb"):
            pdb_id = pdb_file.stem[:4].upper()
            if pdb_id not in set(univ["pdb_id"]):
                continue
            try:
                text = pdb_file.read_text(errors="ignore")
            except Exception:
                continue
            n_parsed += 1

            # Parse SEQADV lines
            for m in seqadv_re.finditer(text):
                res_name, chain, seq_num, comment = m.groups()
                if any(flag in comment.upper() for flag in ENGINEERED_FLAGS):
                    # This PDB is a mutant; look for its WT partner in known12
                    for wt_pdb in known_wt:
                        if (wt_pdb, pdb_id) not in set(zip(known12["WT_PDB"], known12["MUT_PDB"])):
                            candidates.append({
                                "candidate_source"     : "seqadv_parse",
                                "discovery_method"     : "D_seqadv",
                                "wt_pdb_candidate"     : wt_pdb,
                                "mut_pdb_candidate"    : pdb_id,
                                "group_title_key"      : f"seqadv:{pdb_id}",
                                "mutation_annotations" : json.dumps([{
                                    "residue": res_name, "chain": chain,
                                    "seq_num": seq_num, "annotation_source": "SEQADV"
                                }]),
                                "confidence_score"     : 0.6,
                                "notes"                : f"SEQADV ENGINEERED in {pdb_id}",
                            })
                            break  # only flag once per mutant PDB

    log.info(f"  SEQADV discovery: parsed {n_parsed} local PDB files, {len(candidates)} candidates")
    return candidates


# ---------------------------------------------------------------------------
# Discovery Module E: Protein-family expansion
# ---------------------------------------------------------------------------

PROTEIN_FAMILY_PATTERNS = {
    "p53"              : re.compile(r"\bp53\b|\bTP53\b|\btumor.?suppressor", re.I),
    "ETS"              : re.compile(r"\bETS\b|\bPU\.1\b|\bFLI1\b|\bGABP", re.I),
    "homeodomain"      : re.compile(r"\bhomeodomain\b|\bHox\b|\bPax\b|\bPaired\b", re.I),
    "zinc_finger"      : re.compile(r"\bzinc.?finger\b|\bZn.?finger\b|\bZIF\b", re.I),
    "bZIP"             : re.compile(r"\bbZIP\b|\bGCN4\b|\bCREB\b|\bATF\b", re.I),
    "helix_turn_helix" : re.compile(r"\bhelix.?turn.?helix\b|\bHTH\b|\blambda\b", re.I),
    "NF-kB"            : re.compile(r"\bNF.?[kK][Bb]\b|\bRel\b|\bRelA\b", re.I),
    "GATA"             : re.compile(r"\bGATA\b", re.I),
    "IHF_HU"           : re.compile(r"\bIHF\b|\bHU\b|\bintegration.?host", re.I),
    "Engrailed"        : re.compile(r"\bengrailed\b|\bEn\b", re.I),
    "Antennapedia"     : re.compile(r"\bantennapedia\b|\bAntp\b", re.I),
    "mismatch_repair"  : re.compile(r"\bMutL\b|\bMutS\b|\bMLH\b|\bMSH\b", re.I),
    "STAT"             : re.compile(r"\bSTAT\b|\bSTAT3\b|\bSTAT5\b", re.I),
    "nuclear_receptor" : re.compile(r"\bnuclear.?receptor\b|\bGR\b|\bERR\b|\bRAR\b", re.I),
}


def discover_family_expansion(univ: pd.DataFrame, reg: pd.DataFrame,
                               known12: pd.DataFrame) -> list[dict]:
    """
    Known Stage-12 protein families often have more members in the PDB.
    Find PDB entries in the same family that are NOT yet in Stage 12.
    """
    candidates = []
    if reg.empty:
        return candidates

    title_col = next((c for c in reg.columns if "title" in c), None)
    if title_col is None:
        return candidates
    pdb_col = next((c for c in reg.columns if "pdb" in c and "id" in c), reg.columns[0])

    reg_sub = reg[[pdb_col, title_col]].dropna(subset=[title_col]).copy()
    reg_sub["pdb"] = reg_sub[pdb_col].astype(str).str.strip().str.upper()
    reg_sub["title"] = reg_sub[title_col].astype(str)

    known_all = set(known12["WT_PDB"]) | set(known12["MUT_PDB"])
    dna_pdbs  = set(univ[univ["has_dna_signal"] == True]["pdb_id"])

    # Annotate family membership
    family_members: dict[str, list[str]] = {fam: [] for fam in PROTEIN_FAMILY_PATTERNS}

    for _, row in reg_sub.iterrows():
        pdb = row["pdb"]
        if pdb not in dna_pdbs or len(pdb) != 4:
            continue
        for fam, pat in PROTEIN_FAMILY_PATTERNS.items():
            if pat.search(row["title"]):
                family_members[fam].append(pdb)

    for fam, members in family_members.items():
        in_known  = [p for p in members if p in known_all]
        not_known = [p for p in members if p not in known_all]
        if not in_known or not not_known:
            continue

        # Check if not_known entries have mutation keywords
        for np_ in not_known:
            row = reg_sub[reg_sub["pdb"] == np_]
            if row.empty:
                continue
            title = row["title"].iloc[0]
            has_mut = bool(MUTANT_KEYWORDS.search(title))
            codes = extract_mutation_annotations(title)

            for kp in in_known[:3]:   # limit fan-out
                candidates.append({
                    "candidate_source"     : "family_expansion",
                    "discovery_method"     : "E_family_expansion",
                    "wt_pdb_candidate"     : kp,
                    "mut_pdb_candidate"    : np_,
                    "group_title_key"      : f"family:{fam}",
                    "mutation_annotations" : json.dumps(codes),
                    "confidence_score"     : 0.55 if has_mut else 0.35,
                    "notes"                : f"Family '{fam}'; title: {title[:80]}",
                })

    log.info(f"  Family-expansion discovery: {len(candidates)} candidate pairs found")
    return candidates


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    log.info("=" * 70)
    log.info("STAGE 13 – SCRIPT 101: REVERSE DISCOVERY")
    log.info("=" * 70)

    univ     = load_universe()
    known12  = load_stage12_known()
    reg      = load_registry()
    affinity = load_affinity_databases()

    log.info(f"\nAffinity DB rows available: {len(affinity)}")

    all_candidates: list[dict] = []

    # Run all discovery modules
    log.info("\n--- Module A: Title-group discovery ---")
    all_candidates.extend(discover_title_groups(univ, reg))

    log.info("\n--- Module B: PDB-prefix family discovery ---")
    all_candidates.extend(discover_prefix_families(univ, known12))

    log.info("\n--- Module C: Bio-key expansion ---")
    all_candidates.extend(discover_biokey_expansion(univ, known12, affinity))

    log.info("\n--- Module D: SEQADV parsing ---")
    all_candidates.extend(discover_from_seqadv(univ, known12))

    log.info("\n--- Module E: Protein-family expansion ---")
    all_candidates.extend(discover_family_expansion(univ, reg, known12))

    if not all_candidates:
        log.warning("No candidates discovered. Exiting.")
        return

    cands = pd.DataFrame(all_candidates)

    # Dedup by (wt, mut) pair
    cands["pair_key"] = cands.apply(
        lambda r: "_".join(sorted([str(r["wt_pdb_candidate"]),
                                   str(r["mut_pdb_candidate"])])),
        axis=1,
    )
    # Keep highest-confidence instance of each pair
    cands = cands.sort_values("confidence_score", ascending=False)
    cands = cands.drop_duplicates(subset="pair_key", keep="first")

    # Exclude pairs already validated in Stage 12
    known_pairs = set(zip(known12["WT_PDB"], known12["MUT_PDB"]))
    pre_filter = len(cands)
    cands = cands[
        ~cands.apply(
            lambda r: (r["wt_pdb_candidate"], r["mut_pdb_candidate"]) in known_pairs,
            axis=1,
        )
    ].copy()
    log.info(f"\nDeduplication: {pre_filter} → {len(cands)} unique novel candidates")

    # Add status column for downstream verification
    cands["verification_status"] = "PENDING"
    cands["label_provenance"] = "EXPERIMENTAL"   # hard requirement

    # Sort by confidence descending
    cands = cands.sort_values("confidence_score", ascending=False).reset_index(drop=True)
    cands["stage13_candidate_id"] = [f"S13C_{i:04d}" for i in range(len(cands))]

    # Save
    cands.to_parquet(OUT_CANDS, index=False)
    log.info(f"\nWritten: {OUT_CANDS}  ({len(cands)} candidates)")

    # Summary report
    with open(OUT_REPORT, "w") as f:
        f.write("STAGE 13 – REVERSE DISCOVERY SUMMARY\n")
        f.write(f"Generated: {datetime.utcnow().isoformat()}Z\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Stage 12 known pairs              : {len(known12[['WT_PDB','MUT_PDB']].drop_duplicates())}\n")
        f.write(f"Universe PDB entries              : {len(univ)}\n")
        f.write(f"Novel candidate pairs discovered  : {len(cands)}\n\n")
        f.write("By discovery method:\n")
        f.write(cands["discovery_method"].value_counts().to_string())
        f.write("\n\nConfidence distribution:\n")
        f.write(cands["confidence_score"].describe().to_string())
        f.write("\n\nTop 50 highest-confidence candidates:\n")
        top = cands.nlargest(50, "confidence_score")[
            ["stage13_candidate_id","wt_pdb_candidate","mut_pdb_candidate",
             "discovery_method","confidence_score","notes"]
        ]
        f.write(top.to_string(index=False))
        f.write(f"\n\nSHA-256 candidates file: {sha12(OUT_CANDS)}\n")

    log.info(f"Written: {OUT_REPORT}")
    log.info("Stage 13 Script 101 COMPLETE.")


if __name__ == "__main__":
    main()
