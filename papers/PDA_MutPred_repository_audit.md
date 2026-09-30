# PDA-MutPred Official Implementation & Repository Audit

## Repository Search & Discovery

- **Target Work:** PDA-MutPred (Harini et al., *Int. J. Biol. Macromol.* 2026)
- **Primary Source:** Linked on the official web server homepage ([https://web.iitm.ac.in/bioinfo2/pdamutpred/](https://web.iitm.ac.in/bioinfo2/pdamutpred/))

---

## Identified Repository 1 (Official)

- **URL:** [https://github.com/Harinikannan98/PDA-Mut-Pred](https://github.com/Harinikannan98/PDA-Mut-Pred)
- **Owner:** Harinikannan98 (Dr. K. Harini, first author, IIT Madras)
- **Repository Name:** PDA-Mut-Pred
- **Default Branch:** main
- **Latest Commit SHA (README):** 5d8cde5227dafbb571079b5e473974601ebb0794
- **Date Accessed:** 2026-08-18
- **Official Status:** YES (Explicitly hyperlinked on the authors' IIT Madras web server)

### Repository Contents
1. README.md: Basic description and dependency installation notes.
2. pdpredict_new_github.py: Python CGI server inference script (partially truncated at line 286 in remote repo).
3. a_20vdrch.csv: Van der Waals contact radii / distance reference matrix for 20 standard amino acids.
4. dna_4vdrch.csv: Van der Waals contact radii / distance reference matrix for 4 DNA nucleotides (DA, DC, DG, DT).
5. potential_res.csv: Statistical residue-nucleotide contact potential / interaction scoring matrix.
6. otabase.txt: Rotamer library table used by FoldX / structural modeling.
7. x3dna-dssr: 64-bit Linux executable binary for DSSR (Dissecting the Spatial Structure of RNA/DNA).
8. style4.css, index.txt, ooter.txt: Web template assets for the IIT Madras CGI portal.

### Dependencies & Environment Specification
- **Python Version Required:** Python 3.7+ (python3.7 environment referenced in shebang: #!/opt/websites/anaconda/envs/hari_37/bin/python).
- **Python Libraries Listed in README/Code:**
  - scikit-learn (sklearn) — regression and cross-validation
  - iopython (Bio, Bio.PDB) — PDB parsing, residue extraction, structure manipulation
  - 
etworkx — residue interaction network graph analysis
  - iographs — protein contact network generation
  - pandas, 
umpy — numerical tables and matrix operations
- **External Bioinformatic Software / Binaries Required:**
  - **FoldX** (v4/v5): For calculating free energy of unfolding and point mutation energetics ($\Delta\Delta G_{fold}$). Requires academic license from CRG ([https://foldxsuite.crg.eu/](https://foldxsuite.crg.eu/)).
  - **3DNA / DSSR (x3dna-dssr)**: For DNA secondary structure / single-vs-double stranded detection.
  - **NACCESS**: For atomic and residue solvent accessible surface area (SASA).
  - **DSSP**: For secondary structure assignment.
  - **HBPLUS**: For hydrogen bonding calculations.

### Pretrained Models & Checkpoints
- **Pretrained Checkpoints:** **NOT AVAILABLE** in the GitHub repository (no .pkl, .joblib, .pt, .onnx, or .json model weight files present).
- **Training Code:** **NOT AVAILABLE** in the repository (only an incomplete web server inference frontend pdpredict_new_github.py is committed).

### Dataset Links
- Web Server Dataset URL: [https://web.iitm.ac.in/bioinfo2/pdamutpred/dataset.html](https://web.iitm.ac.in/bioinfo2/pdamutpred/dataset.html)
- Source Database: ProNAB ([http://web.iitm.ac.in/bioinfo2/pronab/](http://web.iitm.ac.in/bioinfo2/pronab/))

---

## Related Repositories by the Authors

1. **PRA-Mut-Pred** ([https://github.com/Harinikannan98/PRA-Mut-Pred](https://github.com/Harinikannan98/PRA-Mut-Pred)): Protein-RNA mutation affinity prediction tool by the same lab.
2. **PDA-PreD** ([https://github.com/Harinikannan98/PDA-PreD](https://github.com/Harinikannan98/PDA-PreD)): Baseline protein-DNA wild-type binding affinity prediction tool.
