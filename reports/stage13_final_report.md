# Stage 13 Final Report: Reverse Discovery of Protein-DNA Structure Pairs

_Generated: 2026-10-04 06:25 UTC_

> **Frozen Stage 10/11 benchmark is UNCHANGED. No models were trained.**
> All novel pairs are provisional and require structural alignment validation.

## 1. Executive Summary

| Metric | Value |
|--------|-------|
| Stage 12 frozen pairs | **121** |
| PDB universe searched | 768 entries (757 with DNA signal) |
| Raw candidates generated | 740 |
| Verification PASS | 700 |
| Verification FAIL (rejected) | 30 |
| Verification SOFT (pending) | 10 |
| After novelty dedup | 68 |
| **Extended pool total** | **246** (121 frozen + 68 novel) |
| Frozen benchmark contamination | ✅ NONE |

## 2. Stage 12 Frozen Baseline

- **121 unique WT↔MUT pairs** — FROZEN, will not be altered
- GOLD: 49 | SILVER: 91 | BRONZE: 37
- SHA-256 baseline: `0f8ea8c5f43a`

## 3. Stage 13 Discovery Pipeline

### 3.1 PDB Universe (Script 100)

- 768 unique PDB IDs assembled from 4 sources
- 757 entries carry a DNA/nucleic-acid signal
- 108 already in Stage 12 baseline
- **660 new PDB entries to search**

### 3.2 Reverse Discovery Modules (Script 101)

| Module | Method | Candidates |
|--------|--------|-----------|
| A – Title keyword grouping | `A_title_grouping` | 0 |
| B – PDB prefix-family | `B_prefix_family` | 556 |
| C – Bio-key + affinity DB | `C_biokey_affinity` | 108 |
| D – SEQADV header parsing | `D_seqadv` | 76 |
| E – Protein-family expansion | `E_family_expansion` | 0 |
| **Total (de-duplicated)** | — | **740** |

### 3.3 Verification Engine (Script 102)

Applied 6 hard + 4 soft criteria (identical rules to Stage 12):

**Hard criteria:**
- V01 Valid 4-char PDB codes
- V02 Distinct PDB IDs
- V03 DNA signal present
- V04 Resolution ≤ 3.5 Å (X-ray) / ≤ 4.0 Å (cryo-EM)
- V05 Experimental method is X-ray or cryo-EM (NMR excluded)
- V07 Not already in Stage 12 set

**Soft criteria:**
- S01 Resolution ≤ 2.5 Å
- S02 Explicit mutation annotation present
- S03 Deposition within 10 years of partner
- S04 Protein family in Stage 12 whitelist

Result: **700 PASS / 10 SOFT / 30 FAIL**

### 3.4 Novelty Deduplication (Script 103)

Removed:
- Pairs where both PDBs already in Stage 12 (new orderings, not new data)
- Prefix-family candidates without SEQADV or affinity-DB corroboration
- Biological duplicates (multiple pairs for same mutation → keep best)

Result: **68 genuinely novel pairs** after deduplication

## 4. Novel Pairs Quality Distribution

| Tier | Count | Meaning |
|------|-------|---------|
| GOLD\* | 6 | Mutation annotated + res ≤ 2.5 Å + conf ≥ 0.60 |
| SILVER\* | 1 | Res ≤ 3.0 Å + conf ≥ 0.50 |
| BRONZE\* | 42 | Res ≤ 3.5 Å |
| PENDING | 19 | Unknown resolution; needs API fetch |

> \* = Provisional tier. Final tier assigned after structural alignment.

## 5. Discovery Method Breakdown (Novel Pairs)

| Method | Novel Pairs |
|--------|------------|
| `B_prefix_family` | 59 |
| `C_biokey_affinity` | 8 |
| `D_seqadv` | 1 |

## 6. Extended Pool

The **Stage 13 extended pool** contains **246 total entries**:
- **121 Stage 12 frozen pairs** (GOLD/SILVER/BRONZE — unchanged)
- **68 Stage 13 provisional pairs** (GOLD*/SILVER*/BRONZE*/PENDING)

This pool is available for future structural alignment and target extraction.
The frozen Stage 10/11 ML benchmark draws ONLY from Stage 12 pairs.

## 7. Data Integrity

| File | SHA-256 (first 12) |
|------|-------------------|
| `stage13_pdb_universe.parquet` | `edd5ca59030e` |
| `stage13_reverse_candidates.parquet` | `fe7570ea5e3e` |
| `stage13_verified_candidates.parquet` | `b998c24a2dfb` |
| `stage13_novel_pairs.parquet` | `e74cf4e7aa9a` |
| `stage13_extended_pool.parquet` | `71cd2548dba5` |
| `frozen_benchmark_manifest_stage10.csv` | `51db0fa2dd31` |

## 8. What Remains (Next Steps)

The 68 novel pairs require **structural alignment validation** to become
first-class Stage 13 data. Specifically:

1. Fetch the 68 novel PDB entries from RCSB if not available locally
2. Run the Stage 12 15-point verification engine on each pair
3. Compute structural targets (ΔContacts, ΔHBonds, ΔBSA, ΔDisplacement)
4. Merge confirmed pairs into a Stage 13 dataset
5. The 19 PENDING pairs require RCSB API resolution lookup first

---
_Stage 13 discovery pipeline complete. Frozen Stage 10/11 benchmark unaltered._