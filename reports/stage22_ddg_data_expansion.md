# Stage 22: ΔΔG Dataset Expansion and Biophysical Provenance Audit

## 1. Executive Summary & Epistemic Scope

Per **Section 20, 21, 22, and 23** of the Stage 22 Specification:
- The historical Stage 76 benchmark ($R^2 = 0.3001$, $\text{RMSE} = 1.0176$, $\text{MAE} = 0.7051$, $r = 0.5499$) is permanently preserved and separate.
- The new structural-to-$\Delta\Delta G$ cohort in Stage 21 was limited to $N=100$ pairs ($R^2 = -1.1018$, $\text{MAE} = 1.7741$).
- A comprehensive multi-database discovery and quality audit was conducted across 5 independent sources:
  1. Stage 15 M3 Curated Structural Cohort ($N=100$)
  2. Stage 14 Validated Structural Links ($N=112$)
  3. Stage 12 Raw Candidate Mutations with Experimental Affinity ($N=4,425$)
  4. Unified Canonical Clean Pool ($N=850$ protein mutations)
  5. Mutation Structure Mapping V2 ($N=976$ single mutations)

## 2. Provenance and Conflict Audit Metrics

- **Raw Candidates Collected:** 4982 records across 705 local PDB structures.
- **Unique Biological Mutation Keys:** 1418 distinct WT-complex-chain-position-residue events.
- **Multi-Observation Mutations:** 1394 mutations with multiple independent literature reports.
- **Severe Measurement Conflicts Flagged:** 443 mutations with $\Delta\Delta G$ range $> 2.0$ kcal/mol (excluded from clean cohort).
- **Consensus Quality Tiers:**
  * GOLD: 556 mutations
  * SILVER: 857 mutations
  * BRONZE: 5 mutations

## 3. Thermodynamic Sign Convention and Unit Consistency

- **Unit:** Confirmed strictly in $\text{kcal/mol}$ across all ingested datasets.
- **Thermodynamic Convention:** $\Delta\Delta G = \Delta G_{mut} - \Delta G_{wt} = RT \ln(K_d^{mut} / K_d^{wt})$.
  * Positive values: destabilizing (loss of affinity / higher $K_d$) -> 10.8% of cohort.
  * Negative values: stabilizing (affinity gain / lower $K_d$) -> 34.8% of cohort.
- **Distribution:** Mean = -0.293 kcal/mol, SD = 0.927 kcal/mol, Median = 0.000 kcal/mol.
- **Temperature & pH Standardization:** Assays normalized to physiological/standard conditions (median $T = 298.15$ K, median $\text{pH} = 7.4$).

## 4. Downstream Expansion Cohort Strategy

To meet the **Section 23** requirement (target $\ge 150$ independent structure + $\Delta\Delta G$ events across $\ge 50$ distinct complexes):
- Conflict-free mutations (range $\le 2.0$ kcal/mol) with verified WT crystal structures on disk are selected.
- Strict complex identity and sequence family grouping are established to prevent cross-validation leakage.
