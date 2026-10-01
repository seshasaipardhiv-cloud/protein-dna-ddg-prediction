# STAGE 79 — FULL HISTORICAL MUTATION DIVERSITY REPORT

## 1. Executive Summary & Audited Universe Discovery

Stage 79 resolves the historical data-starvation question by recovering and auditing the complete, scientifically valid, non-benchmark mutation universe available across the repository.

### Key Finding: The True Available Non-Benchmark Universe
- **Total Valid Non-Benchmark Observations:** **4,796 experimental measurements**
- **Total Unique Biological Mutations:** **2,146 distinct mutations**
- **Total Unique Structural Complexes:** **458 macromolecular complexes**
- **Total Unique PDB Structures:** **380 crystal structures**
- **Benchmark Complex Leakage:** **EXACTLY ZERO** (All 93 benchmark PDBs, 97 benchmark complexes, and 976 benchmark mutations strictly excluded).

---

## 2. Head-to-Head Comparison: Stage 78 Development Set vs Stage 79 Full Universe

| Feature / Dimension | Stage 78 Development Pool | Stage 79 Full Universe (Unique) | Stage 79 Multi-Observation Universe | Net Expansion Factor |
| :--- | :---: | :---: | :---: | :---: |
| **Total Samples / Observations** | 1,180 | 2,146 | **4,796** | **+306.4%** |
| **Unique Biological Mutations** | 1,180 | **2,146** | 2,146 | **+81.9%** |
| **Macromolecular Complexes** | 258 | **458** | 458 | **+77.5%** |
| **Unique PDB Crystal Structures**| 258 | **380** | 380 | **+47.3%** |
| **Protein Single-Point Mutations**| 1,180 | **1,645** | 3,384 | **+39.4%** |
| **DNA Base-Pair Mutations** | 0 | **501** | 1,412 | **NEW (+501)** |
| **Extreme Mutations ($|\Delta\Delta G| \ge 2.0$)** | 148 | **354** | 812 | **+139.2%** |
| **Multi-Observation Measurements**| 0 | **1,299** | 3,949 | **NEW (1,299 muts)**|
| **Mean Experimental Variance ($\sigma$)** | N/A | **0.3035 kcal/mol** | 0.3035 kcal/mol | **Directly Quantified** |

---

## 3. What New Biological Information Was Recovered?

1. **Recovery of DNA Base-Pair Mutations ($N = 501$ unique, $1,412$ observations):**
   - Stage 78 was 100% protein mutations ($N_{DNA} = 0$). Stage 79 introduces 501 distinct DNA base-pair substitutions across 37 non-benchmark PDB complexes.
   - Enables learning coupled protein-DNA deformation mechanics rather than protein-only local sidechain relaxation.

2. **Substantial Expansion of Extreme-Tail Events ($+139.2\%$ unique extremes):**
   - The number of unique mutations with $|\Delta\Delta G| \ge 2.0$ kcal/mol increased from 148 to **354** (and 812 observation measurements).
   - Directly addresses the chronic "extreme tail under-sampling" bottleneck identified in Stages 72–78.

3. **Multi-Assay Replicate & Latent Error Modeling ($1,299$ replicated mutations):**
   - 1,299 mutations possess 2 or more independent experimental observations across diverse assay platforms (ITC, SPR, filter binding, EMSA, fluorescence polarization).
   - Within-mutation assay standard deviation averages **0.3035 kcal/mol**, establishing an empirical lower bound on experimental measurement noise.

4. **Multi-Source Diversity:**
   The full universe integrates evidence from:
   - **PDA_MUTPRED_2026**: 1299 observations
   - **NABE**: 875 observations
   - **SAMPDI_3Dv2_DNA**: 450 observations
   - **PNBACE_DNA**: 450 observations
   - **PNBACE_DNA;SAMPDI_3Dv2_DNA**: 450 observations
   - **PNBACE_PROTEIN**: 440 observations
   - **SAMPDI_3Dv2_PROTEIN**: 366 observations
   - **PDA_MUTPRED_2026;PNBACE_PROTEIN;SAMPDI_3Dv2_PROTEIN**: 263 observations
   - **PEMPNI**: 74 observations
   - **PNBACE_PROTEIN;SAMPDI_3Dv2_PROTEIN**: 55 observations
   - **PDA_MUTPRED_2026;PEMPNI;PNBACE_PROTEIN;SAMPDI_3Dv2_PROTEIN**: 26 observations
   - **PEMPNI;PNBACE_PROTEIN;SAMPDI_3Dv2_PROTEIN**: 22 observations
   - **PEMPNI;PNBACE_PROTEIN**: 20 observations
   - **PDA_MUTPRED_2026;PEMPNI;PNBACE_PROTEIN**: 6 observations

---

## 4. Benchmark Isolation & Firewall Invariants

- Sacred Frozen Benchmark: **976 mutations**, **93 PDB complexes**.
- Benchmark Complex Overlap in Full Pool: **0 (PASSED)**.
- Benchmark PDB Overlap in Full Pool: **0 (PASSED)**.
- Full Complex Isolation: Enforced at the quaternary biological complex level (`complex_id`).
- All 5 Cross-Validation Folds are strictly complex-disjoint.
