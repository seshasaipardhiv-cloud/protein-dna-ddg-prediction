# PDA-MutPred Dataset Acquisition Investigation Report

## Executive Summary
This report documents the official sources, accessibility, and acquisition requirements for the **PDA-MutPred** dataset (1,169 mutations across 256 protein-DNA complexes). Automated direct programmatic retrieval from the official server is blocked by a bot-mitigation CAPTCHA challenge on web.iitm.ac.in.

---

## 1. Required Data Items & Acquisition Status

| Required item | Available? | Official source | Download method | Manual action required? |
|---|---|---|---|---|
| **1,169 mutation records** | YES | PDA-MutPred Web Server (https://web.iitm.ac.in/bioinfo2/pdamutpred/dataset.html) & ProNAB | Browser visit + CAPTCHA solve | **YES** (CAPTCHA blocks automated fetch) |
| **256 PDB complexes** | YES | RCSB PDB (https://files.rcsb.org/download/) | Programmatic REST API / wget once IDs extracted | **NO** (Fully automated via RCSB PDB) |
| **Experimental ΔΔG** | YES | PDA-MutPred dataset.html & ProNAB | Included in mutation table | **YES** (Contained in CAPTCHA-protected table) |
| **100 blind-test mutations** | PARTIALLY | PDA-MutPred dataset.html / publication description | Included in dataset table / split annotation | **YES** (Must be verified from downloaded table) |
| **Protein sequences** | YES | RCSB PDB structures / UniProt | Extracted from downloaded PDB structures | **NO** (Automated via Biopython) |
| **DNA sequences** | YES | RCSB PDB structures | Extracted from downloaded PDB structures / DSSR | **NO** (Automated via Biopython / 3DNA) |
| **WT structures** | YES | RCSB PDB (https://files.rcsb.org/download/{pdb_id}.pdb) | Automated batch download | **NO** (Fully automated) |
| **Mutation annotations** | YES | PDA-MutPred dataset.html (Chain:WT_Pos_Mut) | Contained in mutation table | **YES** (Contained in CAPTCHA-protected table) |

---

## 2. Investigation of ProNAB & Official PDA-MutPred Resources

### A. ProNAB Database (https://web.iitm.ac.in/bioinfo2/pronab/)
1. **Can the complete benchmark be downloaded directly via API?** No public unauthenticated REST API or direct FTP dump is provided for the specific 1,169 mutation benchmark.
2. **Downloadable table:** ProNAB allows querying protein-DNA mutants, but bulk downloads are either rate-limited or directed through contact requests.
3. **PDB IDs, ΔΔG, WT/Mutant, Chain IDs:** Fully present in the ProNAB database schema.

### B. PDA-MutPred Web Server (https://web.iitm.ac.in/bioinfo2/pdamutpred/)
1. **Dataset URL:** https://web.iitm.ac.in/bioinfo2/pdamutpred/dataset.html (linked from datasetdetails.html).
2. **Access Barrier:** The server returns HTTP 200 with an HTML image captcha (/captcha.gif, Error 338: "Validation needed due to detection of invalid input from this client IP address").
3. **Policy Adherence:** In accordance with research rules, no automated CAPTCHA bypassing was attempted.

### C. Official GitHub Repository (https://github.com/Harinikannan98/PDA-Mut-Pred)
1. **Available Assets:** Contact distance reference tables (a_20vdrch.csv, dna_4vdrch.csv, potential_res.csv), rotamer library (otabase.txt), and DSSR binary (x3dna-dssr).
2. **Missing Assets:** The raw mutation CSV table, training split labels, and processed feature tables are **NOT present** in the GitHub repository.

---

## 3. Dataset Reconstruction Assessment

- Can the 1,169 mutations be reconstructed purely by filtering the raw ProNAB database without the authors' dataset table?
  - ProNAB contains thousands of protein-nucleic acid interaction entries. The authors applied specific inclusion filters (single missense mutation, resolved protein-DNA complex in RCSB PDB, experimental free energy change, valid wild-type residue matching PDB coordinates).
  - Without the exact table published by the authors on dataset.html, an independent reconstruction may result in minor discrepancies in complex inclusion or mutant filtering.
  - **Verdict:** Exact benchmark reconstruction cannot currently be guaranteed without the authors' curated dataset table from https://web.iitm.ac.in/bioinfo2/pdamutpred/dataset.html.

---

## 4. Manual Download Instructions

Because automated scripts cannot solve the human verification CAPTCHA on the IIT Madras server, a one-time manual download of the dataset page is required.

1. **What to download:** The dataset table containing the 1,169 mutation entries with PDB ID, mutation identifier, and experimental $\Delta\Delta G$.
2. **Official Source URL:** [https://web.iitm.ac.in/bioinfo2/pdamutpred/dataset.html](https://web.iitm.ac.in/bioinfo2/pdamutpred/dataset.html)
3. **Exact Destination:** A:\project\data\raw\pda_mutpred_dataset.html (or A:\project\data\raw\pda_mutpred_dataset.csv / .txt)
4. **Expected Contents:** HTML table or text lines with columns:
   - PDB ID (e.g. 1aay)
   - Mutation (e.g. A:F51A)
   - Experimental ΔΔG (in $\text{kcal/mol}$)
   - DNA Strand / Functional Class (if provided)
5. **Verification Protocol:**
   - Verify file is non-empty and located at A:\project\data\raw\
   - Parse total rows to confirm exactly 1,169 mutation records across 256 unique PDB complex IDs
   - Check value ranges for experimental $\Delta\Delta G$
