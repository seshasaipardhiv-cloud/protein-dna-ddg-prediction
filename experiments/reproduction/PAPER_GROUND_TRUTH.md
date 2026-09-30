# Authoritative Ground Truth: PDA-MutPred Primary Publication

## 1. Primary Publication Metadata & Citation
* **Exact Title:** PDA-MutPred: Reliable prediction of binding affinity change upon mutation in protein-DNA complexes
* **Authors:** K. Harini, Nobuaki Yasuo, Masakazu Sekijima, and M. Michael Gromiha
* **Journal:** International Journal of Biological Macromolecules
* **Volume / Article ID:** Volume 373, Article 153205 (June 2026)
* **DOI:** [10.1016/j.ijbiomac.2026.153205](https://doi.org/10.1016/j.ijbiomac.2026.153205)
* **PMID:** 42349588
* **Web Server:** [https://web.iitm.ac.in/bioinfo2/pdamutpred/](https://web.iitm.ac.in/bioinfo2/pdamutpred/)

---

## 2. Published Dataset Specifications & Ground-Truth Counts
* **Total Curated Mutations:** **1,169 single amino-acid mutations** (Curated from ProNAB database).
* **Total Unique Protein-DNA Complexes:** **256 PDB crystal structures**.
* **Training & 10-Fold Cross-Validation Set:** **1,069 mutations**.
* **Independent Blind Test Set:** **100 mutations** held out from the 1,169 total dataset.
* **Target Value:** Experimental binding affinity change upon mutation:
  $$\Delta\Delta G = \Delta G_{mut} - \Delta G_{wt} \quad (\text{kcal/mol})$$

---

## 3. Published Feature Architecture (30 Dimensions across 6 Categories)
1. **Interface Atomic Contacts & Potentials:** Total atom contacts ($N_{contact}$), 9 atom-pair contact types ($N_{CC}, N_{CN}, N_{CO}, N_{NN}, N_{NO}, N_{OO}, N_{CP}, N_{NP}, N_{OP}$), and statistical contact potential ($E_{pot}$ from `potential_res.csv`).
2. **Hydrogen Bonding:** Side-chain ($N_{HB,side}$) and backbone ($N_{HB,back}$) hydrogen bonds to DNA.
3. **Solvent Accessibility & Secondary Structure:** Bound complex relative accessibility ($RSA_{complex}$), free protein relative accessibility ($RSA_{free}$), surface burial ($\Delta ASA_{binding}$), and secondary structure state ($SS_{helix}, SS_{sheet}, SS_{turn}, SS_{coil}$).
4. **Thermodynamics & Physicochemical Shifts:** Protein unfolding free energy change ($\Delta\Delta G_{fold}$ from FoldX `BuildModel`), and amino acid property shifts ($\Delta Hydropathy, \Delta Volume, \Delta Charge, \Delta pI, \Delta MW$).
5. **Residue Interaction Network Centrality:** Closeness ($C_{close}$), Degree ($C_{deg}$), and Betweenness ($C_{bet}$) centralities on $C_\alpha$ contact graph ($<7.0\text{ \AA}$).
6. **DNA Macromolecular Topology:** Binary strandedness ($DNA_{ds} \in \{0, 1\}$) from DSSR.

---

## 4. Published Model Algorithms & Evaluation Metrics
* **Baseline Linear Model:** Multiple Linear Regression (MLR).
* **Final Primary Non-Linear Model:** XGBoost Regressor (Extreme Gradient Boosting).
* **Cross-Validation Scheme:** 10-Fold Cross-Validation.
* **Evaluation Metrics:** Pearson correlation ($r$), Spearman rank correlation ($\rho$), Mean Absolute Error (MAE in $\text{kcal/mol}$), Root Mean Squared Error (RMSE in $\text{kcal/mol}$).

---

## 5. Catalog of Major Published Result IDs

| Result ID | Experiment Name | Dataset Context | Feature Set | Model Architecture | Published Metric & Value | Paper Section / Table |
|---|---|---|---|---|---|---|
| **R01** | 10-Fold Cross-Validation Overall | 1,069 ProNAB mutations | Full feature vector | XGBoost Regressor | **Pearson $r = 0.69$, MAE $= 0.73\text{ kcal/mol}$** | Abstract; Section 3.1; Table 1 |
| **R02** | 10-Fold Cross-Validation Linear | 1,069 ProNAB mutations | Linear feature subset | Multiple Linear Regression (MLR) | **Pearson $r = 0.58$, MAE $= 0.81\text{ kcal/mol}$** | Section 3.1; Table 1 |
| **R03** | Independent Blind Test Set | 100 held-out mutations | Full feature vector | Final XGBoost Model | **Pearson $r = 0.65$, MAE $= 0.60\text{ kcal/mol}$** | Abstract; Section 3.3; Table 3 |
| **R04** | Double-Stranded DNA Subgroup | dsDNA mutation subset | Full feature vector | XGBoost (dsDNA) | **Pearson $r = 0.70$, MAE $= 0.71\text{ kcal/mol}$** | Section 3.2; Table 2 |
| **R05** | Single-Stranded DNA Subgroup | ssDNA mutation subset | Full feature vector | XGBoost (ssDNA) | **Pearson $r = 0.61$, MAE $= 0.88\text{ kcal/mol}$** | Section 3.2; Table 2 |
| **R06** | Top Feature Importance Ranking | 1,069 ProNAB mutations | All 30 features | GBDT Split Gain / Gini | **$N_{contact}, \Delta\Delta G_{fold}, E_{pot}, N_{HB,side}, C_{close}$** | Section 3.4; Figure 3 |
