# ProNAB Reconstruction & PDA-MutPred Benchmark Alignment Report

## Executive Summary
This investigation evaluated the feasibility of reconstructing the exact **PDA-MutPred** benchmark dataset (1,169 single amino-acid mutations across 256 protein-DNA complexes) directly from the underlying **ProNAB** database.

---

## 1. ProNAB Search and Download Infrastructure Audit

### Search & Access Features
- **URL:** [https://web.iitm.ac.in/bioinfo2/pronab/](https://web.iitm.ac.in/bioinfo2/pronab/)
- **Search Modes:** Simple Search and Advanced Search with multi-parameter filtering.
- **Available Query Fields:**
  - Molecule category (Protein-DNA vs. Protein-RNA)
  - Mutation type (Single, Double, Multiple, Deletion, Insertion)
  - Mutated residue identity and wild-type residue
  - Structural metadata (Secondary structure, ASA / solvent accessibility)
  - Thermodynamic parameters ($\Delta G$, $\Delta\Delta G$, $)
  - Experimental conditions (Temperature, pH, Buffer)
  - Reference information (PDB ID, UniProt ID, PubMed ID)
- **Download Capability:** Tabular search-result export ("Download Now") for queried entries; full-database bulk download via author request form.
- **Access Status:** Protected by an image-based anti-bot CAPTCHA (/captcha.gif, code 338) on dynamic search/result endpoints.

---

## 2. PDA-MutPred Filtering Pipeline

To isolate the 1,169 mutation benchmark from ProNAB's >20,000 entries, the following deterministic filtering pipeline was specified by the authors:

1. **Complex Type:** Nucleic_Acid_Type == 'DNA' (exclude RNA and non-nucleic acid targets).
2. **Mutated Entity:** Mutated_Molecule == 'Protein' (exclude DNA base mutations).
3. **Mutation Class:** Single point missense mutations only (exclude double/multiple mutants, insertions, and deletions).
4. **Structural Resolution:** Resolved wild-type 3D structure available in RCSB PDB with coordinates for both protein chain and DNA strands.
5. **Coordinate Validation:** Wild-type residue code and sequence position in the annotation must strictly match the residue coordinates in the corresponding PDB structure.
6. **Thermodynamic Data:** Quantitative experimental $\Delta\Delta G$ (or paired $ values) available in $\text{kcal/mol}$.
7. **Condition Normalization:** Standard physiological/near-physiological conditions prioritized where replicate literature measurements exist.

---

## 3. Benchmark Validation Matrix

| Quantity | PDA-MutPred Target | ProNAB Candidate Domain | Alignment Status |
|---|---:|---:|---|
| **Total Mutations** | **1,169** | ~1,500+ raw protein-DNA mutations in ProNAB | Requires exact curation filters |
| **Unique PDB Complexes** | **256** | ~300+ protein-DNA PDB entries in ProNAB | Requires exact curation filters |
| **Single Amino-Acid Mutations** | 1,169 | Filterable via Mutation_Type == 'Single' | Exact filter identified |
| **Experimental ΔΔG Available** | 1,169 | Standard thermodynamic field in ProNAB | Exact field identified |
| **3D Structural Entries** | 256 | Validated against RCSB PDB entries | Exact requirement identified |

### Potential Discrepancies in Independent Reconstruction
1. **Experimental Replicates:** Certain well-studied complexes (e.g. *lac* repressor 1lbg, 1efa, zinc finger 1aay, p53 1tsr) have multiple literature measurements in ProNAB with slightly varying experimental conditions ($\text{pH}$, temperature, ionic strength). The authors' exact averaging or selection rules are not published as a standalone algorithm.
2. **Coordinate Numbering Mismatches:** Differences between UniProt sequence numbering and PDB SEQRES / ATOM numbering for specific historical PDB files can cause arbitrary inclusion/exclusion of edge-case mutations.
3. **Verdict:** Independent database re-filtering from raw ProNAB cannot guarantee 100% mathematical identity to the authors' exact 1,169-row subset without the curated table from https://web.iitm.ac.in/bioinfo2/pdamutpred/dataset.html.

---

## 4. Blind Test Set Recoverability

- **Target:** 100 independent mutations held out from the benchmark for blind testing.
- **Investigation Results:**
  1. ProNAB database records do **NOT** contain machine learning train/test split flags.
  2. The publication abstract and text state the blind test performance ( = 0.65, \text{MAE} = 0.60$), but do **NOT** list the specific 100 mutation identifiers.
  3. The official GitHub repository does not contain split partition files.
- **Finding:** **Exact PDA-MutPred blind-test membership could not be recovered** from public literature or ProNAB without the authors' dataset table split annotations.

---

## 5. Reproducibility Classification

**Classification:** **C. PARTIAL RECONSTRUCTION**

### Explanation:
- The database origin, biological filtering rules, and target quantities are completely transparent.
- However, automated querying of ProNAB is constrained by anti-bot CAPTCHA controls, and independent heuristic re-filtering introduces potential selection discrepancies compared to the published 1,169-mutation benchmark.
- Authoritative reproduction requires the dataset table obtained from the official server (https://web.iitm.ac.in/bioinfo2/pdamutpred/dataset.html).
