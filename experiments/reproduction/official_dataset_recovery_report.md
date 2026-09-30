# Exhaustive Official Dataset Recovery Report: PDA-MutPred (2026)

## Executive Summary
An exhaustive investigation of all legitimate public resources was conducted to locate the official **PDA-MutPred** dataset (1,169 single amino-acid mutations across 256 protein-DNA complexes, including the 100-mutation blind test set).

---

## 1. Exhaustive Resource Audit Results

### A. Official PDA-MutPred Web Server (https://web.iitm.ac.in/bioinfo2/pdamutpred/)
- **Dataset Landing Page:** datasetdetails.html contains the text *"Click here to access the dataset."* linking directly to dataset.html.
- **Target Underlying Resource:** dataset.html serves the dataset table dynamically. However, automated programmatic HTTP requests to dataset.html are intercepted by the host web application firewall / anti-bot challenge (/captcha.gif, Error Code 338).
- **Static File Inspection:** No unauthenticated static flat files (e.g., 	rain.txt, 	est.txt, dataset.csv, data.zip) are exposed or indexed on the server.

### B. Official GitHub Repository Audit (Harinikannan98/PDA-Mut-Pred)
- **Branches:** main (single branch).
- **Tags & Releases:** 0 releases, 0 tags.
- **Issues & PRs:** 0 open/closed issues, 0 pull requests.
- **Complete Commit History (3 commits total):**
  1. d99a45a9 (*2025-08-04*): Create README.md
  2. c139834 (*2025-08-04*): Add files via upload (added a_20vdrch.csv, dna_4vdrch.csv, potential_res.csv, otabase.txt, style4.css, x3dna-dssr)
  3. b1285c7 (*2025-08-04*): Add files via upload (added ooter.txt, index.txt, pdpredict_new_github.py)
- **Deleted File / Tree Analysis:** No dataset files, training logs, split lists, or checkpoints were ever committed or subsequently deleted in the Git tree.

### C. Other Author Repositories (Harinikannan98)
- PDA-PreD: Contains wild-type complex benchmarks (hist.txt), but no mutation dataset.
- PRA-Mut-Pred: Contains RNA mutation training data (
ew_rna_train5.csv), but no protein-DNA mutation data.
- PRA-Pred: Protein-RNA wild-type prediction only.

### D. Publisher & Open Data Repositories
- **Elsevier / ScienceDirect (10.1016/j.ijbiomac.2026.153205):** Does not host standalone dataset tables in supplementary materials; references the IIT Madras web server.
- **Open Repositories (Zenodo, Figshare, Mendeley Data, Dryad):** No public dataset archives indexed for PDA-MutPred.
- **ProNAB Official Portal (https://web.iitm.ac.in/bioinfo2/pronab/):** Full dataset downloads require direct author communication.

---

## 2. Final Classification & Recommendation

### Classification: **C. ONLY PRO-NAB RECONSTRUCTION AVAILABLE (WITHOUT MANUAL SERVER DOWNLOAD / AUTHOR CONTACT)**

### Evidence Summary:
1. The exact 1,169-mutation training/test dataset is **not published in any open Git repository, supplementary file, or public archive**.
2. The authoritative dataset table resides exclusively on the authors' web server (https://web.iitm.ac.in/bioinfo2/pdamutpred/dataset.html) behind an interactive browser CAPTCHA challenge.
3. Independent heuristic re-filtering from raw ProNAB can produce a candidate subset (~1,200–1,500 mutations), but **cannot mathematically guarantee exact 1-to-1 fidelity to the published 1,169 benchmark and the 100 blind test mutations**.

---

## 3. Recommended Immediate Action

To guarantee 100% authentic reproduction fidelity:
1. **Option 1 (Direct Browser Download):** Open https://web.iitm.ac.in/bioinfo2/pdamutpred/dataset.html in your web browser, complete the verification, and save the resulting HTML/table to A:\project\data\raw\pda_mutpred_dataset.html.
2. **Option 2 (Direct Author Contact):** Request the official benchmark CSV and 100-mutation blind test split list directly from the corresponding author:
   * **Prof. M. Michael Gromiha** (gromiha@iitm.ac.in), Protein Bioinformatics Lab, Department of Biotechnology, IIT Madras.
