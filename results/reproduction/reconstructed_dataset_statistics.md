# ProNAB-Derived Dataset Statistics & PDA-MutPred Comparison Report

## Dataset Identification
* **Dataset Name:** ProNAB-derived PDA-MutPred baseline dataset (mmCSM-NA curation)
* **Source:** `http://biosig.unimelb.edu.au/mmcsm_na/static/datasets/single_mutations.csv` (Nguyen et al., 2021; Pires & Ascher, 2017; curated from ProNIT/ProNAB)
* **Raw File:** `A:/project/data/raw/pronab_derived_mmcsm_na_single_mutations_raw.csv`
* **Processed File:** `A:/project/data/processed/pronab_derived_protein_dna_mutations.csv`
* **Status:** Acquired and validated for reproduction baseline

---

## 1. Dataset Audit & Statistical Summary

| Property | Value |
|---|---:|
| **Total mutations (Protein–DNA single)** | **976** |
| **Unique complexes (PDBs)** | **93** |
| **Missing ΔΔG** | **0** |
| **Duplicate records** | **0** |
| **Unique WT residues** | **20** |
| **Unique mutant residues** | **20** |
| **Most frequent PDBs** | 1EFA (71), 1MHT (53), 1RUN (41), 1J5N (40), 2BPF (40) |
| **ΔΔG mean** | **-0.222 kcal/mol** |
| **ΔΔG median** | **-0.060 kcal/mol** |
| **ΔΔG standard deviation** | **1.217 kcal/mol** |
| **ΔΔG minimum** | **-6.190 kcal/mol** |
| **ΔΔG maximum** | **+3.030 kcal/mol** |

---

## 2. Comparison with Published PDA-MutPred Target

| Property | Published PDA-MutPred | Our Obtained ProNAB Subset | Difference / Discrepancy |
|---|---:|---:|---:|
| **Mutations** | 1,169 | 976 | -193 (-16.5%) |
| **Complexes** | 256 | 93 | -163 (-63.7%) |
| **Blind Test Set** | 100 | UNKNOWN | Split labels not published in open repos |
| **Dataset Source** | Curated ProNAB (IIT Madras web server) | Open ProNIT/ProNAB curation (Biosig Lab) | Server WAF blocked direct web export |

### Explanation of Discrepancy:
* The published PDA-MutPred (2026) paper states 1,169 mutations across 256 complexes, curated internally from the 20,452-entry ProNAB database.
* Our acquired dataset contains 976 protein-DNA single point mutations across 93 complexes compiled by the University of Melbourne / Cambridge Biosig laboratory directly from ProNIT/ProNAB.
* In accordance with Rule 1 and Rule 4, we do NOT fabricate or randomly sample 193 dummy entries to match 1,169. We operate strictly on genuine, verified experimental measurements.

---

## 3. First 5 Records in Processed Dataset

1. `mmCSM_DNA_0001` | PDB: `1A02` (Chain F) | Mutation: `K148A` | NA: `dsDNA` | $\Delta\Delta G$: `-0.16 kcal/mol` | Resolution: 2.7 Å | UniProt: `P01100`
2. `mmCSM_DNA_0002` | PDB: `1A02` (Chain F) | Mutation: `K153A` | NA: `dsDNA` | $\Delta\Delta G$: `-0.14 kcal/mol` | Resolution: 2.7 Å | UniProt: `P01100`
3. `mmCSM_DNA_0003` | PDB: `1A02` (Chain J) | Mutation: `K268A` | NA: `dsDNA` | $\Delta\Delta G$: `-0.33 kcal/mol` | Resolution: 2.7 Å | UniProt: `P05412`
4. `mmCSM_DNA_0004` | PDB: `1A02` (Chain J) | Mutation: `K278A` | NA: `dsDNA` | $\Delta\Delta G$: `-0.08 kcal/mol` | Resolution: 2.7 Å | UniProt: `P05412`
5. `mmCSM_DNA_0005` | PDB: `1A02` (Chain J) | Mutation: `K283A` | NA: `dsDNA` | $\Delta\Delta G$: `-0.16 kcal/mol` | Resolution: 2.7 Å | UniProt: `P05412`
