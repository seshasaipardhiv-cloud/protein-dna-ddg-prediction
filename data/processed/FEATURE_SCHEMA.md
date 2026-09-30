# PDA-MutPred Standardized Feature Matrix Schema

## 1. File Specification
* **Target File:** `A:/project/data/processed/pda_mutpred_feature_matrix.csv`
* **Row Cardinality:** Exactly 1 row per mutation (976 rows total).
* **Target Column:** `DeltaDeltaG` (Experimental binding affinity change in $	ext{kcal/mol}$).

---

## 2. Column Definitions & Data Types

| Column Name | Category | Data Type | Range / Format | Description |
|---|---|---|---|---|
| `Entry_ID` | Identifier | String | `mmCSM_DNA_XXXX` | Unique baseline record identifier |
| `PDB` | Identifier | String | 4-letter alphanumeric | RCSB PDB Complex identifier |
| `Chain` | Identifier | String | 1-2 characters | Mutated protein chain |
| `Position` | Identifier | Integer | $\ge 1$ | PDB residue sequence number |
| `WT_Residue` | Identifier | String | Single letter (A-Y) | Wild-type amino acid |
| `Mutant_Residue` | Identifier | String | Single letter (A-Y) | Mutant amino acid |
| `Structure_State` | Metadata | String | Categorical | `WT_CRYSTAL` vs `WT_CRYSTAL_REVERSE_PAIR` |
| `Mapping_Status` | Metadata | String | Categorical | `DIRECT_MATCH`, `ALANINE_SCAN_CONVENTION`, `MUTANT_STRUCTURE` |
| **`DeltaDeltaG`** | **Target** | **Float** | **$-6.19$ to $+3.03$** | **Experimental $\Delta\Delta G$ in $	ext{kcal/mol}$** |
| `N_contacts_total` | Interface | Integer | $\ge 0$ | Total intermolecular atomic contacts ($d \le r_{vdw} + 0.5	ext{ \AA}$) |
| `N_contacts_CC` | Interface | Integer | $\ge 0$ | Carbon-Carbon interface contacts |
| `N_contacts_CN` | Interface | Integer | $\ge 0$ | Carbon-Nitrogen interface contacts |
| `N_contacts_CO` | Interface | Integer | $\ge 0$ | Carbon-Oxygen interface contacts |
| `N_contacts_NN` | Interface | Integer | $\ge 0$ | Nitrogen-Nitrogen interface contacts |
| `N_contacts_NO` | Interface | Integer | $\ge 0$ | Nitrogen-Oxygen interface contacts |
| `N_contacts_OO` | Interface | Integer | $\ge 0$ | Oxygen-Oxygen interface contacts |
| `N_contacts_CP` | Interface | Integer | $\ge 0$ | Carbon-Phosphorus interface contacts |
| `N_contacts_NP` | Interface | Integer | $\ge 0$ | Nitrogen-Phosphorus interface contacts |
| `N_contacts_OP` | Interface | Integer | $\ge 0$ | Oxygen-Phosphorus interface contacts |
| `E_contact_potential` | Interface | Float | Real | Statistical residue-DNA contact potential score |
| `N_HB_sidechain` | Hydrogen Bonds | Integer | $\ge 0$ | Side-chain hydrogen bonds to DNA |
| `N_HB_backbone` | Hydrogen Bonds | Integer | $\ge 0$ | Local backbone hydrogen bonds |
| `RSA_complex` | Surface | Float | $0.0 - 100.0$ | Relative solvent accessibility in complex ($\%$) |
| `RSA_free` | Surface | Float | $0.0 - 100.0$ | Relative solvent accessibility in apo-protein ($\%$) |
| `Delta_ASA_binding` | Surface | Float | $\ge 0.0$ | Bound burial area: $ASA_{free} - ASA_{complex}$ ($	ext{\AA}^2$) |
| `SS_Helix` | Secondary Struct | Binary | $0$ or $1$ | Indicator for alpha-helix ($lpha, 3_{10}, \pi$) |
| `SS_Sheet` | Secondary Struct | Binary | $0$ or $1$ | Indicator for beta-sheet / strand |
| `SS_Coil` | Secondary Struct | Binary | $0$ or $1$ | Indicator for coil / loop |
| `SS_Turn` | Secondary Struct | Binary | $0$ or $1$ | Indicator for turn conformation |
| `Delta_Hydropathy` | Physicochemical | Float | $-9.0$ to $+9.0$ | Kyte-Doolittle hydropathy difference ($Mut - WT$) |
| `Delta_Volume` | Physicochemical | Float | Real | Zamyatnin van der Waals volume difference ($	ext{\AA}^3$) |
| `Delta_Charge` | Physicochemical | Integer | $-2$ to $+2$ | Formal charge shift at pH 7.0 |
| `Delta_pI` | Physicochemical | Float | Real | Isoelectric point shift ($pI_{mut} - pI_{wt}$) |
| `Delta_MW` | Physicochemical | Float | Real | Molecular weight difference ($	ext{Da}$) |
| `RIN_Closeness` | Network | Float | $0.0 - 1.0$ | Residue interaction network closeness centrality |
| `RIN_Degree` | Network | Float | $0.0 - 1.0$ | Residue interaction network normalized degree |
| `RIN_Betweenness` | Network | Float | $0.0 - 1.0$ | Residue interaction network betweenness centrality |
| `DNA_IsDoubleStranded` | DNA Context | Binary | $0$ or $1$ | 1 for dsDNA, 0 for ssDNA |
| `DeltaDeltaG_fold` | Thermodynamics | Float | Real | Protein unfolding stability change ($	ext{kcal/mol}$) |

---

## 3. Data Preprocessing & Missing-Value Policy
* **Missing Value Handling:** With 100% resolved 3D structures (Phase 4B), structural features have 0 missing values. If an external stability tool returns a non-convergence exception for an atypical residue, the median value across the training fold is imputed.
* **Feature Normalization:** Standard Z-score scaling ($x' = (x - \mu) / \sigma$) must be computed strictly inside each training fold during cross-validation to prevent data leakage.
