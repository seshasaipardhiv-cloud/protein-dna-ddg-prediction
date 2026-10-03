# Stage 9 Benchmark Reconciliation & Integrity Audit

## Executive Summary

This document resolves the central scientific inconsistencies identified in previous reports (Stages 4–8):
1. **The 8-Complex vs 12-PDB Inconsistency:** Identified the exact historical and structural reason why reports stated "8 unseen complexes" while tables contained 12 PDB entries.
2. **The Zero-Homology Claim Audit:** Performed a rigorous pairwise sequence alignment audit between all test sequences and clean training data, uncovering why the "zero 30% homology" claim was violated.
3. **Training Quarantine Leakage:** Identified that past evaluation scripts (Stages 6–8) inadvertently included 89 quarantined computational pairs in `dev_df` training via `split_partition != "final_experimental_test"`.
4. **Historical Comparability Matrix:** Established clear comparability ratings (COMPARABLE vs PARTIALLY COMPARABLE) for past reported numbers.

---

## 1. Resolution of the 8-Complex vs 12-PDB Inconsistency

### The Observed Conflict
In the Stage 8 report (and identically in Stages 6 and 7), the narrative stated:
> *"N = 26 experimental mutation events across 8 unseen complexes"*

Yet the accompanying per-complex table contained 12 distinct PDB IDs:
`1A73`, `1AAY`, `1CRX`, `1OUQ`, `1U0C`, `1XNS`, `2GIH`, `2VS8`, `3KXT`, `3WTS`, `3WTT`, `6B0Q`.

### Investigation & Root Cause
Our audit traced the origin of this discrepancy to the dataset evolution between Stage 2 and Stage 4:
1. **Initial Core Dataset (8 WT PDBs):** In early stages, the primary experimental dataset consisted of 8 WT crystal structures stored in `data/raw/pdb/`:
   `1A73`, `1AAY`, `1U0C`, `2GIH`, `3KXT`, `3WTS`, `3WTT`, `6B0Q`.
   *(Note that `3WTS` and `3WTT` are two crystal forms of Cas9, representing 7 biological families).*
2. **Dataset Expansion (4 Additional PDBs):** In Script 14 (`14_split_generation.py`), 4 expanded experimental structures were incorporated from `data/raw/expanded_pdbs/`:
   `1CRX`, `1OUQ`, `1XNS`, `2VS8`.
3. **Biological Complex Grouping vs PDB Counts:**
   - `1CRX`, `1OUQ`, and `1XNS` are three crystal structures of the exact same biological protein: the human **Max transcription factor homodimer** bound to DNA (all assigned to Graph Component 18).
   - `3WTS` and `3WTT` are two crystal structures of the exact same enzyme: **Streptococcus pyogenes Cas9** bound to sgRNA and DNA (both assigned to Graph Component 13).
   - When collapsed by biological macromolecular complex, the 12 PDB entries map to **9 isolated graph components** (or 8 distinct transcription factor / nuclease functional classes if Cas9 forms are collapsed).
4. **Narrative Shorthand Persistence:**
   The phrase "8 unseen complexes" was written as a narrative shorthand in Stage 4 documentation and was repeatedly copied forward into Stage 5, 6, 7, and 8 executive summaries without updating the text to state "12 PDB structures across 9 structural components (N=26)".

### Canonical Ground Truth
From Stage 9 onward, all documents, code, and tables must use precise terminology:
> **The frozen test benchmark consists of exactly $N = 26$ experimental mutation pairs, spanning 16 unique mutation events across 12 unique WT PDB structures and 9 isolated structural graph components.**

---

## 2. Verification of the Zero-Homology Claim

### The Prior Claim
Previous stages claimed:
> *"Strict zero 30% sequence-identity overlap with training data (`cluster_30` disjoint)."*

### Audit Methodology
We extracted the full protein sequence for every test chain from its corresponding PDB structure and computed global pairwise sequence identity against all 190 unique protein chains in the clean training/development pool ($N=1,013$ pairs) using Biopython's pairwise global aligner (`match=2, mismatch=-1, open_gap=-2.0, extend_gap=-0.5`).

Sequence identity was computed as:
$$\text{Identity} = \frac{\text{Identical Aligned Residues}}{\min(\text{Length}_{\text{test}}, \text{Length}_{\text{train}})}$$

### Empirical Results

| Metric | Measured Value | Prior Claim | Discrepancy |
| :--- | :---: | :---: | :--- |
| **Maximum Sequence Identity** | **98.68%** | $\le 30.0\%$ | **+68.68% (Extreme Overlap)** |
| **Mean Sequence Identity** | **55.10%** | $\le 30.0\%$ | **+25.10%** |
| **Minimum Sequence Identity** | **38.27%** | $\le 30.0\%$ | **+8.27%** |
| **Test Chains $\ge 30\%$ Identity** | **16 / 16 (100%)** | 0 / 16 (0%) | **All chains violate < 30%** |
| **Test Chains $\ge 25\%$ Identity** | **16 / 16 (100%)** | 0 / 16 (0%) | **All chains violate < 25%** |
| **Test Chains $\ge 20\%$ Identity** | **16 / 16 (100%)** | 0 / 16 (0%) | **All chains violate < 20%** |

### Top High-Homology Collisions Identified:
1. **`1U0C` (CAP, Chains A & B) vs `1G9Z_A`:** **98.68%** sequence identity (Catabolite activator protein is present in both train and test under different PDB accessions).
2. **`3KXT` (p53 core, Chain A) vs `3LWI_B`:** **98.21%** sequence identity (p53 core domain is present in both train and test).
3. **`1CRX`, `1OUQ`, `1XNS` (Max bHLH) vs `7CC9_B`:** **52.76%** sequence identity.
4. **`2GIH` (Engrailed homeodomain) vs `2NTZ_B`:** **43.64%** sequence identity.
5. **`6B0Q` (MBD1) vs `2KO0_A`:** **42.53%** sequence identity.

### Why Did This Happen?
In Script 14 (`14_split_generation.py`), sequence clustering was loaded from an external file:
`cluster_file = Path("artifacts/stage108/stage108_complex_to_cluster_30.csv")`.
When a PDB ID was not present in this file, the code fell back to:
```python
c30_id = cluster_map.get(wt_p, abs(hash(wt_p)) % 500 + 1000)
```
Only 4 test PDBs (`1CRX`, `1OUQ`, `1XNS`, `2VS8`) were present in `stage108_complex_to_cluster_30.csv`. The remaining 8 test PDBs (`1A73`, `1AAY`, `1U0C`, `2GIH`, `3KXT`, `3WTS`, `3WTT`, `6B0Q`) were assigned pseudo-random synthetic cluster IDs $\ge 1000$. Because these synthetic IDs were $>1000$, they were mathematically disjoint from training cluster IDs (0–50), creating the **illusion** of a 30% sequence-identity disjoint split while actually containing near-identical homologs (e.g. `1U0C` vs `1G9Z`).

---

## 3. Training Partition Contamination: The 89 Quarantined Pairs

In `14_split_generation.py`, a dedicated quarantine partition was created:
- `excluded_homology_to_test` ($N = 89$ computational pairs).
These were computational mutations designed on the same WT PDB complexes as the test set.

However, in evaluation scripts 83 (Stage 6), 86 (Stage 7), and 89 (Stage 8), the development cohort was filtered using:
```python
dev_df = merged[merged["split_partition"] != "final_experimental_test"]
```
This inadvertently included the 89 quarantined pairs in the training set for Ridge and Huber regression models.

**Remediation in Stage 9:**
The clean development pool must be strictly defined as:
```python
clean_dev_df = merged[
    merged["split_partition"].str.startswith("train_") | 
    (merged["split_partition"] == "development_experimental_dev")
]  # Exactly N = 1,013 pairs
```
The 89 quarantined pairs are permanently excluded.

---

## 4. Historical Comparability Matrix

| Stage | Evaluated Test Set | Unique WT PDBs | Training Pool | Retrieval Index | Comparability Status |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **Stage 4** | Exactly N=26 | 12 | Clean Train (N=1,013) | None | **COMPARABLE** |
| **Stage 5** | Exactly N=26 | 12 | Clean Train (N=1,013) | Contained homologous PDBs | **PARTIALLY COMPARABLE** |
| **Stage 6** | Exactly N=26 | 12 | Contaminated (N=1,102) | Excluded self PDB only | **PARTIALLY COMPARABLE** |
| **Stage 7** | Exactly N=26 | 12 | Contaminated (N=1,102) | Excluded self PDB only | **PARTIALLY COMPARABLE** |
| **Stage 8** | Exactly N=26 | 12 | Contaminated (N=1,102) | Excluded self PDB only | **PARTIALLY COMPARABLE** |
