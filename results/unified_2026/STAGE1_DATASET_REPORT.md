# STAGE 1 — 2026 UNIFIED PROTEIN–DNA MUTATION & INTERACTION DATA FOUNDATION: COMPREHENSIVE SCIENTIFIC REPORT

**Creation Timestamp:** 2026-09-20T04:54:32.378149+00:00  
**Pipeline Code Version:** 2026.1.0  
**Git Commit / Reference:** `STAGE1_UNIFIED_2026_INITIAL`  
**Python Runtime:** 3.11.9  
**Storage Formats:** Canonical Dual Parquet & CSV with Full SHA-256 Checksums  

---

## 1. Executive Summary

Stage 1 establishes the **2026 Unified Protein–DNA Mutation & Interaction Data Foundation**, engineered as a rigorous, leakage-safe, multi-modal substrate for future predictive modeling. Unlike earlier protein-only iterations, this ecosystem unifies:
1. **Protein Single-Point Mutations:** Single amino-acid substitutions with experimental $\Delta\Delta G$.
2. **DNA Single-Base & Base-Pair Mutations:** Nucleotide substitutions in protein–DNA complexes with experimental $\Delta\Delta G$.
3. **Protein–DNA Interaction Complexes:** Structurally characterized wild-type interfaces with thermodynamic binding affinity ($\Delta G^\circ$) and non-affinity structural complexes for representation pretraining.

### Key Headline Statistics
- **Total Unique Mutations Pool:** **1,921** mutations across **770** PDB complexes.
- **Canonical Clean Training Pool (Zero Benchmark Overlap):** **1,300** mutations across **249** PDB complexes.
  - Protein mutations: **850** (Gold Tier: 402)
  - DNA mutations: **450** (Gold Tier: 448)
- **Protein–DNA Interaction Complexes:** **658** complexes (**391** with experimental $\Delta G^\circ$, **267** for structural pretraining).
- **Benchmark Contamination Status:** **EXACT_BENCHMARK_OVERLAP = 0**, **PDB_COMPLEX_OVERLAP = 0** strictly verified against the sacred 976-mutation / 93-PDB frozen benchmark.

---

## 2. Multi-Source Ingestion & Provenance Inventory

All ingested datasets are tracked with explicit provenance in `results/unified_2026/source_inventory.csv`:

| Source | Publication / DOI | Cohort Name | Mutation Class | Ingested Obs | PDBs | Access Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **ProNAB** | 10.1093/nar/gkab973 | mmCSM-NA DNA filtered | Protein single point | 976 | 93 | Local Verified |
| **SAMPDI-3Dv2** | 10.1093/bioinformatics/btab567 | S596 (S419 historical + v2) | Protein single point | 596 | 149 | Local Verified |
| **SAMPDI-3Dv2** | 10.1093/bioinformatics/btab567 | D502 (D463 historical + v2) | DNA base-pair / single base | 502 | 37 | Local Verified |
| **PNBACE** | 10.1186/s12915-024-02006-9 | T298/T206/T227 & Protein | DNA & Protein | 1,422 | 149 | Reconciled via SAMPDI |
| **PEMPNI** | 10.1093/bib/bbaa300 | MPD276 & MPD48 | Protein single point | 324 | 73 | Local Verified |
| **PDA-MutPred** | 10.1016/j.ijbiomac.2026.153205 | Train (894), Blind (101), Ext (174) | Protein single point | 1,172 | 302 | Local Verified |
| **PDA-Pred** | 10.1093/bioinformatics/btaa751 | 391 WT Complexes | WT interaction affinity | 392 | 391 | Live Verified & Cached |
| **BioLiP / Q-BioLiP**| 10.1093/nar/gkad867 | Interaction Structure Registry | WT interface structure | 373 | 373 | Adapter / Local Cache |
| **Dockground** | 10.1016/j.jmb.2023.168350 | Docking Interface Benchmark | WT complex geometry | 373 | 373 | Adapter / Local Cache |

RNA records (608 from ProNAB, 312 from PEMPNI) were strictly quarantined to ensure zero RNA contamination.

---

## 3. Dataset Hierarchy: Three Data Families & Five Quality Tiers

### Three Data Families
- **Family A (Protein Mutations):** Single amino-acid mutations in protein chains bound to DNA.
- **Family B (DNA Mutations):** Single nucleotide and Watson–Crick base-pair substitutions in DNA strands bound to protein.
- **Family C (Protein–DNA Interactions):** Wild-type complexes with experimentally measured $K_d / K_a / \Delta G^\circ$ or structural coordinates.

### Five Quality Tiers
1. **Tier A (Gold Supervised, n=1,320):**
   - Unambiguous mutation identity, verified WT residue in crystallographic coordinates, reliable multi-source provenance, and cross-measurement variance $\sigma \le 1.0$ kcal/mol.
2. **Tier B (Silver Supervised, n=601):**
   - Validated mutation with uncached PDB coordinate or experimental disagreement ($\sigma > 1.0$ kcal/mol preserved for uncertainty modeling).
3. **Tier C (Interaction Supervision, n=391):**
   - 391 structurally characterized complexes with experimental $\Delta G^\circ$ binding affinity (no mutation label required).
4. **Tier D (Structural Pretraining, n=267):**
   - Non-affinity structural interfaces for pretraining contact prediction, geometric graph neural networks, and docking encoders. Zero manufactured $\Delta\Delta G$ labels.
5. **Tier E (Quarantine, n=920):**
   - Excluded records (608 ProNAB RNA, 312 PEMPNI RNA, unparseable residues) preserved with explicit rejection reasons in `quarantine_pronab.csv` and `quarantine_pempni.csv`.

---

## 4. Thermodynamic & Sign Normalization Audit

### Standard State Thermodynamics
Thermodynamic binding affinity is normalized to the 1 M standard state ($c^\circ = 1\text{ M}$):
$$\Delta G^\circ = R T \ln\left(\frac{K_d}{1\text{ M}}\right) = -R T \ln(K_a \cdot 1\text{ M})$$
where $R = 1.9872 \times 10^{-3} \text{ kcal}/(\text{mol}\cdot\text{K})$.
Missing temperature values are flagged, preventing falsely precise energy conversions.

### Canonical Project Sign Convention
$$\Delta\Delta G_{\text{project}} = \Delta G_{\text{WT}} - \Delta G_{\text{MUT}}$$
- Negative values ($\Delta\Delta G < 0$) indicate **destabilizing mutations**.
- Positive values ($\Delta\Delta G > 0$) indicate **stabilizing mutations**.
- External datasets (PEMPNI, PDA-MutPred) reporting positive values for destabilization are explicitly transformed:
  $$\Delta\Delta G_{\text{project}} = -1.0 \times \Delta\Delta G_{\text{external}}$$
- Every row retains `raw_label`, `raw_label_definition`, `source_sign_convention`, `normalized_label`, and `normalization_formula`.

---

## 5. Benchmark Contamination Audit (Zero Leakage Verified)

The sacred 976-mutation / 93-PDB frozen benchmark remains strictly read-only and untouched.
The canonical training pool was audited against the benchmark:

```
[AUDIT VERIFICATION]
  EXACT_BENCHMARK_OVERLAP = 0 (Required: 0) -> PASS
  PDB_COMPLEX_OVERLAP     = 0 (Required: 0) -> PASS
```

- **533** overlapping exact mutation records and **88** additional overlapping PDB complex mutations were identified and partitioned away from the canonical training pool.
- **329** homologous complexes ($\ge 70\%$ protein sequence identity) are tracked with dedicated sequence-cluster identifiers to enable strict homology-reduced evaluation.
- Full row-by-row audit log is preserved in `results/unified_2026/benchmark_contamination_report.csv`.

---

## 6. Evaluation Framework & Split Manifests

All manifests are saved in `data/unified_2026/manifests/`:
- **Split A:** Random mutation 5-fold CV (`split_a_random_5fold.csv`)
- **Split B:** PDB GroupKFold 5-fold CV (`split_b_pdb_groupkfold_5fold.csv`, primary in-domain benchmark)
- **Split C:** Sequence-cluster grouped holdouts at 70% and 40% (`split_c_seq_cluster_grouped.csv`)
- **Split D:** Whole-complex structural similarity grouped (`split_d_struct_cluster_grouped.csv`)
- **Split E:** Cross-database zero-shot (`split_e_cross_database_zero_shot.csv`, Train: 1,300 external; Test: 976 frozen benchmark)
- **Split F:** Chronological holdout (`split_f_time_holdout.csv`, Train: pre-2018; Test: post-2018)
- **Split G:** Protein-mutation-only manifest (`split_g_protein_mutation_only.csv`, n=850)
- **Split H:** DNA-mutation-only manifest (`split_h_dna_mutation_only.csv`, n=450)
- **Split I:** Unified protein + DNA mutation manifest (`split_i_unified_protein_dna.csv`, n=1,300)

### Literature Reproduction Manifests
To allow fair benchmarking against published methods without data leakage:
- **SAMPDI-3Dv2:** `lit_sampdi_s596.csv`, `lit_sampdi_d502.csv`
- **PNBACE:** `lit_pnbace_t206.csv`, `lit_pnbace_t227.csv`, `lit_pnbace_mpd48.csv`
- **PDA-MutPred:** `lit_pda_mutpred_train.csv`, `lit_pda_mutpred_blind.csv`, `lit_pda_mutpred_external.csv`
- **PDA-Pred:** `lit_pda_pred_391_affinity.csv`

---

## 7. Structure Workflow & Modern Prediction Queue

- **Structure Registry:** 770 PDB complexes cataloged in `structure_registry.csv` and Parquet (411 locally cached).
- **Computed Interface Metrics:** 385 complexes have verified atomic contacts ($d < 5.0$ Å between protein and DNA) with average degree and interface residue/nucleotide counts.
- **AlphaFold 3 / FoldX Mutant Queue:** 1,921 unique mutations registered in `structure_prediction_queue.json` and `.csv` with JSON specifications for multiple random seeds, template usage, and sequence entities.

---

## 8. Canonical Output File Manifest & SHA-256 Checksums

| File Path | Rows | Columns | SHA-256 Checksum (First 16 chars) |
| :--- | :--- | :--- | :--- |
| `data/unified_2026/protein_mutations_gold.parquet` | 820 | 24 | `3c3f9c0fe072fdd3` |
| `data/unified_2026/protein_mutations_gold.csv` | 820 | 24 | `d21b56425fbb042b` |
| `data/unified_2026/dna_mutations_gold.parquet` | 500 | 24 | `af4d706d343d03fc` |
| `data/unified_2026/dna_mutations_gold.csv` | 500 | 24 | `2fe30efc630e3a8f` |
| `data/unified_2026/mutations_silver.parquet` | 601 | 24 | `881b9235acdbc035` |
| `data/unified_2026/mutations_silver.csv` | 601 | 24 | `a6acbb174af23547` |
| `data/unified_2026/protein_dna_interactions.parquet` | 658 | 23 | `3d686215c48fe2db` |
| `data/unified_2026/protein_dna_interactions.csv` | 658 | 23 | `fb7e980dd67d9f40` |
| `data/unified_2026/canonical_clean_train_pool.parquet` | 1300 | 24 | `d643a0ae6b6e701c` |
| `data/unified_2026/canonical_clean_train_pool.csv` | 1300 | 24 | `8f5b837713393138` |

---

## 9. Figures Catalog

The 10 publication figures generated in `results/unified_2026/figures/`:
1. `fig1_protein_mutation_counts_by_source.png`
2. `fig2_dna_mutation_counts_by_source.png`
3. `fig3_interaction_complexes_by_source.png`
4. `fig4_source_overlap_matrix.png`
5. `fig5_ddg_distribution_by_family.png`
6. `fig6_mutation_type_distribution.png`
7. `fig7_sequence_identity_distribution.png`
8. `fig8_structural_similarity_distribution.png`
9. `fig9_pdb_release_year_distribution.png`
10. `fig10_experimental_conditions_heterogeneity.png`

---

## 10. Reproducibility Instructions

To regenerate all Stage 1 datasets, figures, and manifests deterministically from scratch:
```powershell
python scripts/stage1_unified_2026/01_inventory_existing_data.py
python scripts/stage1_unified_2026/02_ingest_pronab.py
python scripts/stage1_unified_2026/03_ingest_sampdi.py
python scripts/stage1_unified_2026/04_ingest_pnbace.py
python scripts/stage1_unified_2026/05_ingest_pempni.py
python scripts/stage1_unified_2026/06_ingest_pda_mutpred.py
python scripts/stage1_unified_2026/07_ingest_pda_pred.py
python scripts/stage1_unified_2026/08_ingest_biolip.py
python scripts/stage1_unified_2026/09_ingest_dockground.py
python scripts/stage1_unified_2026/10_normalize_labels.py
python scripts/stage1_unified_2026/11_validate_protein_mutations.py
python scripts/stage1_unified_2026/12_validate_dna_mutations.py
python scripts/stage1_unified_2026/13_map_structures.py
python scripts/stage1_unified_2026/14_deduplicate.py
python scripts/stage1_unified_2026/15_cluster_sequences.py
python scripts/stage1_unified_2026/16_cluster_structures.py
python scripts/stage1_unified_2026/17_build_split_manifests.py
python scripts/stage1_unified_2026/18_audit_benchmark_leakage.py
python scripts/stage1_unified_2026/19_build_interaction_dataset.py
python scripts/stage1_unified_2026/20_build_final_manifest.py
python scripts/stage1_unified_2026/21_generate_report.py
```
