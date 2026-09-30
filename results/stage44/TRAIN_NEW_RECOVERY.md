# TRAIN_NEW.CSV RECOVERY AND PROVENANCE REPORT

## 1. Asset Metadata
- **File Name:** `train_new.csv`
- **Recovered Path:** `data/stage44_official/train_new.csv`
- **Source URL:** `https://web.iitm.ac.in/bioinfo2/cgi-bin/pdamutpred/train_new.csv`
- **Retrieval Date:** 2026-09-29
- **File Size:** 12213370 bytes (12.2 MB)
- **SHA-256:** `9c24241e150b9f8a60a99a68ef8740b86b20558709d843b422309901777cb733`
- **Raw Row Count:** 2353
- **Raw Column Count:** 1012
- **Target Column:** `ddg_y` (renamed to `ddg`, located at column index 29)

---

## 2. Dataset Origin & Composition
- **Origin:** Curated dataset compiled from ProNAB (and related binding affinity databases) by Harini et al., combining double-stranded DNA complexes and single-stranded complexes with extensive precomputed structural, FoldX, DSSR, and atom contact features.
- **Strand Breakdown (Raw):**
  - Double-stranded (`strand_y == 'Double'`): 2,069 entries
  - Single-stranded (`strand_y == 'Single'`): 284 entries
  - Total: 2,353 entries
- **Filtering Rules in Official Model (`pdpredict_new_github.py` lines 1094–1097):**
  1. `dataframex.columns = dataframex.columns.str.replace("ddg_y", "ddg")`
  2. `dataframex = dataframex.loc[(dataframex["ddg"] >= -7) & (dataframex["ddg"] <= 7)]` -> Removes 2 extreme outliers (|ddg| > 7). Remaining: 2,351 rows.
  3. `dataframex = dataframex.loc[dataframex['strand_y'] == 'Double']` -> Retains double-stranded complexes. Remaining: **2,067 rows**.
- **Unique PDB Complexes (Double-stranded):** 244 distinct PDB IDs.
- **Target Variable Distribution (Double-stranded, N = 2,067):**
  - Mean: 0.0045 kcal/mol
  - Std: 1.5470 kcal/mol
  - Min: -6.7600 kcal/mol
  - Max: 6.7600 kcal/mol

---

## 3. Official DS Feature Vector (Exact 10 Features)
The official code extracts exactly 10 features in this invariant order:
```python
combo = [
    '37.2',                # Gromiha property 37 (-TdSh) difference rounded to 2 decimals
    '41',                  # Gromiha property 41 (-TdSc) mutant value
    'CN_mut_1',            # mutant NC contact count / total contacts
    'NP_wild_1_diff',      # mutant OO normalized - wild NP normalized
    'ON',                  # wild-type ON contact count
    'SC_wild_diff',        # mutant SO contact count - wild SC contact count
    'StabilityGroup2_mut', # FoldX mutant complex StabilityGroup2
    'aa:aa_x',             # x3DNA-DSSR aa:aa hydrogen bond count
    'diff_donor',          # HBplus mutant donor count - wild donor count
    'helix dipole'         # FoldX wild-type complex helix dipole
]
```

## 4. Verification and Absence of Substitutions
- Zero synthetic or surrogate values are present in this table.
- All 10 feature columns are populated with official precomputed numerical values.
- Training the official model `StandardScaler() + SVR(C=5.0, epsilon=0.2, gamma='auto', kernel='rbf')` on these 2,067 rows reproduces the repository README results:
  - **Self-consistency:** Pearson $r = 0.7490$, $\text{MAE} = 0.6774$ kcal/mol (Matches README $r \approx 0.74$, $\text{MAE} \approx 0.68$).
  - **10-fold CV (authors' jackknife test):** Pearson $r = 0.64$, $\text{MAE} = 0.83$ kcal/mol (Matches README $r \approx 0.64$, $\text{MAE} \approx 0.82$).
