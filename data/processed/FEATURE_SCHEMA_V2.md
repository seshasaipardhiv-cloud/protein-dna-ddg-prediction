# Verified PDA-MutPred Feature Matrix Schema (V2)

## 1. Schema Overview
* **Dataset Target:** ProNAB-derived PDA-MutPred baseline dataset (`pronab_derived_protein_dna_mutations.csv`)
* **Row Count:** Exactly 976 rows.
* **Target Feature:** `DeltaDeltaG` (kcal/mol).

---

## 2. Verified Feature Specifications

| Feature_ID | Feature_Name | Biological_Category | Paper_Evidence | Code_Evidence | Exact_Definition | Encoding | Dimension_Count | Tool | Reproducibility_Status | Data_Leakage_Risk |
|---|---|---|---|---|---|---|---:|---|---|---|
| `F01` | `N_contacts_total` | Interface | Harini et al. (2026) | `aa_20vdrch.csv`, `dna_4vdrch.csv` | Intermolecular contacts ($d \le r_i + r_j + 0.5	ext{ \AA}$) | Integer | 1 | BioPython / NumPy | EXACTLY REPRODUCIBLE | NONE |
| `F02` | `N_contacts_CC` | Interface | Harini et al. (2026) | `aa_20vdrch.csv`, `dna_4vdrch.csv` | Carbon-Carbon contacts | Integer | 1 | BioPython / NumPy | EXACTLY REPRODUCIBLE | NONE |
| `F03` | `N_contacts_CN` | Interface | Harini et al. (2026) | `aa_20vdrch.csv`, `dna_4vdrch.csv` | Carbon-Nitrogen contacts | Integer | 1 | BioPython / NumPy | EXACTLY REPRODUCIBLE | NONE |
| `F04` | `N_contacts_CO` | Interface | Harini et al. (2026) | `aa_20vdrch.csv`, `dna_4vdrch.csv` | Carbon-Oxygen contacts | Integer | 1 | BioPython / NumPy | EXACTLY REPRODUCIBLE | NONE |
| `F05` | `N_contacts_NN` | Interface | Harini et al. (2026) | `aa_20vdrch.csv`, `dna_4vdrch.csv` | Nitrogen-Nitrogen contacts | Integer | 1 | BioPython / NumPy | EXACTLY REPRODUCIBLE | NONE |
| `F06` | `N_contacts_NO` | Interface | Harini et al. (2026) | `aa_20vdrch.csv`, `dna_4vdrch.csv` | Nitrogen-Oxygen contacts | Integer | 1 | BioPython / NumPy | EXACTLY REPRODUCIBLE | NONE |
| `F07` | `N_contacts_OO` | Interface | Harini et al. (2026) | `aa_20vdrch.csv`, `dna_4vdrch.csv` | Oxygen-Oxygen contacts | Integer | 1 | BioPython / NumPy | EXACTLY REPRODUCIBLE | NONE |
| `F08` | `N_contacts_CP` | Interface | Harini et al. (2026) | `aa_20vdrch.csv`, `dna_4vdrch.csv` | Carbon-Phosphorus contacts | Integer | 1 | BioPython / NumPy | EXACTLY REPRODUCIBLE | NONE |
| `F09` | `N_contacts_NP` | Interface | Harini et al. (2026) | `aa_20vdrch.csv`, `dna_4vdrch.csv` | Nitrogen-Phosphorus contacts | Integer | 1 | BioPython / NumPy | EXACTLY REPRODUCIBLE | NONE |
| `F10` | `N_contacts_OP` | Interface | Harini et al. (2026) | `aa_20vdrch.csv`, `dna_4vdrch.csv` | Oxygen-Phosphorus contacts | Integer | 1 | BioPython / NumPy | EXACTLY REPRODUCIBLE | NONE |
| `F11` | `E_contact_potential` | Interface | Harini et al. (2026) | `potential_res.csv` | Residue-nucleotide contact potential | Float | 1 | Python / `potential_res.csv` | EXACTLY REPRODUCIBLE | NONE |
| `F12` | `N_HB_sidechain` | Hydrogen Bonds | Harini et al. (2026) | `hbplus` in `pdpredict_new_github.py` | Sidechain-DNA hydrogen bonds | Integer | 1 | BioPython / Geometric rules | EXACTLY REPRODUCIBLE | NONE |
| `F13` | `N_HB_backbone` | Hydrogen Bonds | Harini et al. (2026) | `hbplus` in `pdpredict_new_github.py` | Backbone hydrogen bonds | Integer | 1 | BioPython / Geometric rules | EXACTLY REPRODUCIBLE | NONE |
| `F14` | `RSA_complex` | Solvent Access | Harini et al. (2026) | `naccess` in `pdpredict_new_github.py` | Complex relative accessibility | Float | 1 | FreeSASA / BioPython | REPRODUCIBLE WITH OPEN-SOURCE EQUIVALENT | NONE |
| `F15` | `RSA_free` | Solvent Access | Harini et al. (2026) | `apo_{pdb}.pdb` in `pdpredict_new_github.py` | Apo-protein relative accessibility | Float | 1 | FreeSASA / BioPython | REPRODUCIBLE WITH OPEN-SOURCE EQUIVALENT | NONE |
| `F16` | `Delta_ASA_binding` | Solvent Access | Harini et al. (2026) | `pdpredict_new_github.py:204-205` | $ASA_{free} - ASA_{complex}$ | Float | 1 | FreeSASA / BioPython | REPRODUCIBLE WITH OPEN-SOURCE EQUIVALENT | NONE |
| `F17` | `SS_Helix` | Secondary Struct | Harini et al. (2026) | `dssp` in `pdpredict_new_github.py` | Alpha-helix indicator | Binary | 1 | BioPython DSSP / mkdssp | REPRODUCIBLE WITH OPEN-SOURCE EQUIVALENT | NONE |
| `F18` | `SS_Sheet` | Secondary Struct | Harini et al. (2026) | `dssp` in `pdpredict_new_github.py` | Beta-sheet indicator | Binary | 1 | BioPython DSSP / mkdssp | REPRODUCIBLE WITH OPEN-SOURCE EQUIVALENT | NONE |
| `F19` | `SS_Turn` | Secondary Struct | Harini et al. (2026) | `dssp` in `pdpredict_new_github.py` | Turn conformation indicator | Binary | 1 | BioPython DSSP / mkdssp | REPRODUCIBLE WITH OPEN-SOURCE EQUIVALENT | NONE |
| `F20` | `SS_Coil` | Secondary Struct | Harini et al. (2026) | `dssp` in `pdpredict_new_github.py` | Coil / loop indicator | Binary | 1 | BioPython DSSP / mkdssp | REPRODUCIBLE WITH OPEN-SOURCE EQUIVALENT | NONE |
| `F21` | `DeltaDeltaG_fold` | Thermodynamics | Harini et al. (2026) | `foldx` + `rotabase.txt` | Folding free energy change | Float | 1 | FoldX / Stability Engine | PARTIALLY REPRODUCIBLE | NONE |
| `F22` | `Delta_Hydropathy` | Physicochemical | Harini et al. (2026) | Standard Kyte-Doolittle scale | $Hydro_{mut} - Hydro_{wt}$ | Float | 1 | Python scale dictionary | EXACTLY REPRODUCIBLE | NONE |
| `F23` | `Delta_Volume` | Physicochemical | Harini et al. (2026) | Standard Zamyatnin scale | $Vol_{mut} - Vol_{wt}$ | Float | 1 | Python scale dictionary | EXACTLY REPRODUCIBLE | NONE |
| `F24` | `Delta_Charge` | Physicochemical | Harini et al. (2026) | Formal charge at pH 7.0 | $Charge_{mut} - Charge_{wt}$ | Integer | 1 | Python scale dictionary | EXACTLY REPRODUCIBLE | NONE |
| `F25` | `Delta_pI` | Physicochemical | Harini et al. (2026) | Standard pI scale | $pI_{mut} - pI_{wt}$ | Float | 1 | Python scale dictionary | EXACTLY REPRODUCIBLE | NONE |
| `F26` | `Delta_MW` | Physicochemical | Harini et al. (2026) | Standard amino acid masses | $MW_{mut} - MW_{wt}$ | Float | 1 | Python scale dictionary | EXACTLY REPRODUCIBLE | NONE |
| `F27` | `RIN_Closeness` | Graph Centrality | Harini et al. (2026) | `networkx` in `pdpredict_new_github.py` | Closeness centrality on $C_lpha$ graph | Float | 1 | NetworkX | EXACTLY REPRODUCIBLE | NONE |
| `F28` | `RIN_Degree` | Graph Centrality | Harini et al. (2026) | `networkx` in `pdpredict_new_github.py` | Degree centrality on $C_lpha$ graph | Float | 1 | NetworkX | EXACTLY REPRODUCIBLE | NONE |
| `F29` | `RIN_Betweenness` | Graph Centrality | Harini et al. (2026) | `networkx` in `pdpredict_new_github.py` | Betweenness centrality on $C_lpha$ graph | Float | 1 | NetworkX | EXACTLY REPRODUCIBLE | NONE |
| `F30` | `DNA_IsDoubleStranded` | DNA Context | Harini et al. (2026) | `x3dna-dssr` in `pdpredict_new_github.py` | Double-stranded DNA indicator | Binary | 1 | DSSR / Coordinate parser | EXACTLY REPRODUCIBLE | NONE |

---

## 3. Mathematical Reconciliation Summary

$$	ext{TOTAL BIOLOGICAL FEATURES} = 19$$
$$	ext{TOTAL ENCODED DIMENSIONS} = 30$$

* **Category 1 (Interface Contacts & Potentials):** 2 biological features $ightarrow$ **11 encoded dimensions** ($N_{total}$, 9 atom-pair types, $E_{pot}$)
* **Category 2 (Hydrogen Bonds):** 2 biological features $ightarrow$ **2 encoded dimensions** ($N_{HB,side}$, $N_{HB,back}$)
* **Category 3 (Solvent Accessibility):** 3 biological features $ightarrow$ **3 encoded dimensions** ($RSA_{complex}$, $RSA_{free}$, $\Delta ASA_{bind}$)
* **Category 4 (Secondary Structure):** 1 categorical biological feature $ightarrow$ **4 encoded dimensions** ($SS_{helix}, SS_{sheet}, SS_{turn}, SS_{coil}$)
* **Category 5 (Folding Thermodynamics):** 1 biological feature $ightarrow$ **1 encoded dimension** ($\Delta\Delta G_{fold}$)
* **Category 6 (Physicochemical Shifts):** 5 biological features $ightarrow$ **5 encoded dimensions** ($\Delta Hydro, \Delta Vol, \Delta Charge, \Delta pI, \Delta MW$)
* **Category 7 (Residue Interaction Network):** 3 biological features $ightarrow$ **3 encoded dimensions** ($C_{close}, C_{deg}, C_{bet}$)
* **Category 8 (DNA Macromolecular Topology):** 1 biological feature $ightarrow$ **1 encoded dimension** ($DNA_{ds}$)
