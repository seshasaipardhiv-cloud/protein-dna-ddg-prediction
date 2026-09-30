# STAGE 43 - OFFICIAL PDA-MutPred REPOSITORY AUDIT

**Audited Repository**: https://github.com/Harinikannan98/PDA-Mut-Pred
**Audit Date**: 2026-09-29
**Purpose**: Establish implementation parity before benchmark transfer

---

## 1. REPOSITORY STRUCTURE

| File | Size | Type | Notes |
|------|------|------|-------|
| README.md | 1.6 KB | Documentation | Contains evaluation metrics |
| pdpredict_new_github.py | 47.4 KB | Main script | Full feature extraction + prediction |
| aa_20vdrch.csv | 6.7 KB | Data table | Atom-level VDW/charge params for 20 AAs |
| dna_4vdrch.csv | 3.2 KB | Data table | Atom-level VDW/charge params for 4 DNA bases |
| potential_res.csv | 3.2 KB | Data table | AA x DNA statistical potential energies |
| rotabase.txt | 2.5 MB | FoldX data | FoldX rotamer database |
| x3dna-dssr | 1.3 MB | Linux binary | x3DNA-DSSR |
| footer.txt | 1.4 KB | Web template | CGI footer HTML |
| index.txt | 4.4 KB | Web template | CGI header HTML |
| style4.css | 5.5 KB | Web template | CGI stylesheet |

CRITICAL: Repo does NOT include training dataset, split file, eval script, or model weights.

---

## 2. PUBLISHED PERFORMANCE CLAIMS

README.md:
  Self-consistency: r = 0.74, MAE = 0.68 kcal/mol
  Jack-knife test:  r = 0.64, MAE = 0.82 kcal/mol

Paper (Chandana et al.):
  Average Pearson r ~= 0.69 (jack-knife)
  MAE ~= 0.73 kcal/mol

Ground truth target for Stage 43: jack-knife r=0.64, MAE=0.82

---

## 3. ARCHITECTURE: pdpredict_new_github.py

Pipeline per mutation:
  PDB download -> DNA/protein separation -> FoldX stability ->
  NACCESS SASA -> DSSP SS -> HBplus H-bonds ->
  x3DNA-DSSR base pairs -> NetworkX graph ->
  statistical potentials -> final score

Tool Dependencies:
  FoldX    - DeltaDeltaG     - Windows exe AVAILABLE
  x3dna    - DNA strand      - Linux ONLY
  NACCESS  - SASA            - Linux ONLY (FreeSASA alternative)
  DSSP     - Secondary str   - mkdssp via BioPython
  HBplus   - H-bonds         - Linux ONLY (BioPython alternative)

Prediction model: HARDCODED linear regression coefficients (not sklearn).
No training step at inference. Coefficients recoverable from source code.

Sign convention: DeltaDeltaG = DeltaG_mut - DeltaG_wt
  -> OPPOSITE to project convention; negate predictions before comparison.

---

## 4. STAGE 42 GAP ANALYSIS

Component               | Stage42 Implementation     | Gap
------------------------|----------------------------|------
FoldX DeltaDeltaG       | EmpiricalPotential surrog  | HIGH
x3DNA-DSSR              | Base composition heuristic | HIGH
potential_res.csv       | Approximate from aa_20vdrch| MEDIUM
NACCESS SASA            | FreeSASA (Python)          | MEDIUM
Regression Coefficients | Re-trained on avail data   | HIGH
HBplus                  | BioPython HBOND            | LOW
DSSP                    | BioPython DSSP             | LOW

Root cause: FoldX DeltaDeltaG absent (>40% of signal).
Stage42 r=0.40 vs target r=0.64.

---

## 5. STAGE 43 PARITY STRATEGY

Phase A: Extract exact hardcoded coefficients from pdpredict_new_github.py
Phase B: Integrate potential_res.csv as official statistical potential lookup
Phase C: Improve FoldX surrogate (Flex-ddG / Gilis-Rooman empirical potential)
Phase D: Parity gate: self-consistency r>=0.72, jack-knife r>=0.62, MAE<=0.85

---

## 6. POTENTIAL_RES.CSV SCHEMA

aa,dna_base,pair,potential_3.5,potential_6
ALA,DG,ALA DG,-0.6545,-0.5115
...

20 AAs x 4 DNA bases = 80 rows. Log-odds potentials at 3.5A and 6A cutoffs.
Stage42 did NOT use this table -- used approximation instead.

---

## 7. FILE MANIFEST (data/stage43_official/repo/)

File                    | SHA     | Status
------------------------|---------|--------
pdpredict_new_github.py | 1fdf7bd | Downloaded
aa_20vdrch.csv          | 83a51bd | Downloaded
dna_4vdrch.csv          | 64a092f | Downloaded
potential_res.csv       | 5929c01 | Downloaded
README.md               | 5d8cde5 | Downloaded
rotabase.txt            | b445e7c | Skipped (2.5MB)
x3dna-dssr              | 277ab94 | Skipped (Linux binary)
footer.txt              | bb90f10 | Skipped (web UI)
index.txt               | a6890cf | Skipped (web UI)
style4.css              | 8b161ed | Skipped (web UI)
