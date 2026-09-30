# Structural Data Acquisition & Validation Report

## 1. Executive Summary
* **Benchmark Target:** ProNAB-derived PDA-MutPred baseline dataset
* **Dataset Location:** `A:/project/data/processed/pronab_derived_protein_dna_mutations.csv`
* **PDB Source:** RCSB Protein Data Bank (`https://files.rcsb.org/download/`)
* **Downloaded PDB Location:** `A:/project/data/raw/pdb/`
* **Download Manifest:** `A:/project/data/raw/pdb/DOWNLOAD_MANIFEST.csv`
* **Validation Mapping:** `A:/project/data/processed/mutation_structure_mapping.csv`

---

## 2. Structural Acquisition & Verification Metrics

| Category | Count | Percentage |
|---|---:|---:|
| **Total Mutation Records** | **976** | 100.0% |
| **Unique PDB Complexes** | **93** | 100.0% |
| **PDB Files Successfully Downloaded** | **93** | 100.0% |
| **Failed PDB Downloads** | **0** | 0.0% |
| **Mutation Records with Valid 3D Structures** | **521** | 53.4% |
| **Mutation Records with Invalid / Missing Structures** | **455** | 46.6% |

---

## 3. Structure Failure Breakdown

| Failure Reason | Affected Mutation Records |
|---|---:|
| WT residue mismatch (dataset=A/ALA, PDB=ARG) | 65 |
| WT residue mismatch (dataset=A/ALA, PDB=LYS) | 49 |
| WT residue mismatch (dataset=A/ALA, PDB=ASP) | 28 |
| WT residue mismatch (dataset=A/ALA, PDB=TYR) | 27 |
| WT residue mismatch (dataset=A/ALA, PDB=GLU) | 25 |
| WT residue mismatch (dataset=A/ALA, PDB=SER) | 22 |
| WT residue mismatch (dataset=A/ALA, PDB=LEU) | 16 |
| WT residue mismatch (dataset=A/ALA, PDB=PHE) | 15 |
| WT residue mismatch (dataset=A/ALA, PDB=ASN) | 12 |
| WT residue mismatch (dataset=A/ALA, PDB=TRP) | 11 |
| WT residue mismatch (dataset=A/ALA, PDB=GLN) | 10 |
| WT residue mismatch (dataset=A/ALA, PDB=THR) | 10 |
| WT residue mismatch (dataset=A/ALA, PDB=HIS) | 9 |
| WT residue mismatch (dataset=A/ALA, PDB=VAL) | 7 |
| WT residue mismatch (dataset=F/PHE, PDB=TYR) | 7 |
| WT residue mismatch (dataset=K/LYS, PDB=GLU) | 5 |
| WT residue mismatch (dataset=A/ALA, PDB=ILE) | 5 |
| WT residue mismatch (dataset=N/ASN, PDB=ASP) | 4 |
| WT residue mismatch (dataset=A/ALA, PDB=MET) | 4 |
| WT residue mismatch (dataset=A/ALA, PDB=CYS) | 4 |
| WT residue mismatch (dataset=E/GLU, PDB=ASP) | 3 |
| WT residue mismatch (dataset=L/LEU, PDB=HIS) | 3 |
| WT residue mismatch (dataset=A/ALA, PDB=PRO) | 3 |
| WT residue mismatch (dataset=R/ARG, PDB=HIS) | 2 |
| WT residue mismatch (dataset=T/THR, PDB=ALA) | 2 |
| WT residue mismatch (dataset=Q/GLN, PDB=ASP) | 2 |
| WT residue mismatch (dataset=S/SER, PDB=ASP) | 2 |
| WT residue mismatch (dataset=T/THR, PDB=ASP) | 2 |
| WT residue mismatch (dataset=H/HIS, PDB=ASP) | 2 |
| WT residue mismatch (dataset=K/LYS, PDB=ASP) | 2 |
| WT residue mismatch (dataset=L/LEU, PDB=ASP) | 2 |
| WT residue mismatch (dataset=P/PRO, PDB=GLN) | 2 |
| WT residue mismatch (dataset=G/GLY, PDB=VAL) | 2 |
| WT residue mismatch (dataset=H/HIS, PDB=VAL) | 2 |
| WT residue mismatch (dataset=T/THR, PDB=VAL) | 2 |
| WT residue mismatch (dataset=N/ASN, PDB=HIS) | 2 |
| WT residue mismatch (dataset=G/GLY, PDB=SER) | 2 |
| WT residue mismatch (dataset=A/ALA, PDB=GLY) | 2 |
| WT residue mismatch (dataset=G/GLY, PDB=THR) | 2 |
| WT residue mismatch (dataset=S/SER, PDB=THR) | 2 |
| WT residue mismatch (dataset=H/HIS, PDB=TYR) | 2 |
| WT residue mismatch (dataset=Q/GLN, PDB=ASN) | 2 |
| WT residue mismatch (dataset=E/GLU, PDB=GLN) | 1 |
| WT residue mismatch (dataset=Y/TYR, PDB=PHE) | 1 |
| WT residue mismatch (dataset=T/THR, PDB=LEU) | 1 |
| WT residue mismatch (dataset=T/THR, PDB=ASN) | 1 |
| WT residue mismatch (dataset=Y/TYR, PDB=HIS) | 1 |
| WT residue mismatch (dataset=C/CYS, PDB=ASP) | 1 |
| WT residue mismatch (dataset=D/ASP, PDB=HIS) | 1 |
| WT residue mismatch (dataset=F/PHE, PDB=HIS) | 1 |
| WT residue mismatch (dataset=W/TRP, PDB=HIS) | 1 |
| WT residue mismatch (dataset=G/GLY, PDB=GLN) | 1 |
| WT residue mismatch (dataset=C/CYS, PDB=SER) | 1 |
| WT residue mismatch (dataset=C/CYS, PDB=VAL) | 1 |
| WT residue mismatch (dataset=F/PHE, PDB=VAL) | 1 |
| WT residue mismatch (dataset=L/LEU, PDB=VAL) | 1 |
| WT residue mismatch (dataset=P/PRO, PDB=VAL) | 1 |
| WT residue mismatch (dataset=Q/GLN, PDB=VAL) | 1 |
| WT residue mismatch (dataset=R/ARG, PDB=VAL) | 1 |
| WT residue mismatch (dataset=S/SER, PDB=VAL) | 1 |
| WT residue mismatch (dataset=W/TRP, PDB=VAL) | 1 |
| WT residue mismatch (dataset=C/CYS, PDB=ARG) | 1 |
| WT residue mismatch (dataset=E/GLU, PDB=ARG) | 1 |
| WT residue mismatch (dataset=H/HIS, PDB=ARG) | 1 |
| WT residue mismatch (dataset=L/LEU, PDB=ARG) | 1 |
| WT residue mismatch (dataset=W/TRP, PDB=ARG) | 1 |
| WT residue mismatch (dataset=Y/TYR, PDB=ARG) | 1 |
| WT residue mismatch (dataset=I/ILE, PDB=CYS) | 1 |
| WT residue mismatch (dataset=G/GLY, PDB=GLU) | 1 |
| WT residue mismatch (dataset=G/GLY, PDB=ASN) | 1 |
| WT residue mismatch (dataset=G/GLY, PDB=PRO) | 1 |
| WT residue mismatch (dataset=I/ILE, PDB=VAL) | 1 |
| WT residue mismatch (dataset=E/GLU, PDB=VAL) | 1 |
| WT residue mismatch (dataset=D/ASP, PDB=ALA) | 1 |
| WT residue mismatch (dataset=D/ASP, PDB=LEU) | 1 |
| WT residue mismatch (dataset=Y/TYR, PDB=GLN) | 1 |
| WT residue mismatch (dataset=C/CYS, PDB=THR) | 1 |
| WT residue mismatch (dataset=N/ASN, PDB=THR) | 1 |
| WT residue mismatch (dataset=F/PHE, PDB=TRP) | 1 |
| WT residue mismatch (dataset=G/GLY, PDB=TRP) | 1 |
| WT residue mismatch (dataset=I/ILE, PDB=TRP) | 1 |
| WT residue mismatch (dataset=L/LEU, PDB=TRP) | 1 |
| WT residue mismatch (dataset=P/PRO, PDB=TRP) | 1 |
| WT residue mismatch (dataset=R/ARG, PDB=TRP) | 1 |
| WT residue mismatch (dataset=V/VAL, PDB=TRP) | 1 |
| WT residue mismatch (dataset=V/VAL, PDB=PHE) | 1 |
| WT residue mismatch (dataset=N/ASN, PDB=PRO) | 1 |
| WT residue mismatch (dataset=S/SER, PDB=ARG) | 1 |
| WT residue mismatch (dataset=V/VAL, PDB=THR) | 1 |
| WT residue mismatch (dataset=G/GLY, PDB=ALA) | 1 |
| WT residue mismatch (dataset=F/PHE, PDB=MET) | 1 |
| WT residue mismatch (dataset=G/GLY, PDB=MET) | 1 |
| WT residue mismatch (dataset=I/ILE, PDB=MET) | 1 |
| WT residue mismatch (dataset=L/LEU, PDB=MET) | 1 |
| WT residue mismatch (dataset=T/THR, PDB=MET) | 1 |
| WT residue mismatch (dataset=V/VAL, PDB=MET) | 1 |
| WT residue mismatch (dataset=G/GLY, PDB=ASP) | 1 |
| WT residue mismatch (dataset=V/VAL, PDB=ASP) | 1 |
| WT residue mismatch (dataset=Q/GLN, PDB=GLY) | 1 |
| WT residue mismatch (dataset=N/ASN, PDB=LYS) | 1 |
| WT residue mismatch (dataset=R/ARG, PDB=LEU) | 1 |
| WT residue mismatch (dataset=L/LEU, PDB=SER) | 1 |
| WT residue mismatch (dataset=F/PHE, PDB=SER) | 1 |
| WT residue mismatch (dataset=L/LEU, PDB=THR) | 1 |
| WT residue mismatch (dataset=C/CYS, PDB=GLN) | 1 |
| WT residue mismatch (dataset=K/LYS, PDB=SER) | 1 |
| WT residue mismatch (dataset=V/VAL, PDB=ALA) | 1 |
| WT residue mismatch (dataset=K/LYS, PDB=ARG) | 1 |
| WT residue mismatch (dataset=W/TRP, PDB=TYR) | 1 |
| WT residue mismatch (dataset=S/SER, PDB=TYR) | 1 |
| WT residue mismatch (dataset=L/LEU, PDB=ILE) | 1 |
| WT residue mismatch (dataset=M/MET, PDB=ILE) | 1 |
| WT residue mismatch (dataset=N/ASN, PDB=ILE) | 1 |
| WT residue mismatch (dataset=V/VAL, PDB=ILE) | 1 |
| WT residue mismatch (dataset=H/HIS, PDB=GLN) | 1 |

---

## 4. Preservation of Data Integrity (Rule 4)
* **Zero Silent Deletions:** All records from `pronab_derived_protein_dna_mutations.csv` are preserved verbatim in `mutation_structure_mapping.csv`.
* **Explicit Masking:** Failing records are flagged with `Structure_Valid = FALSE` and explicit failure diagnostic reasons to ensure reproducible filtering in downstream feature calculation.
