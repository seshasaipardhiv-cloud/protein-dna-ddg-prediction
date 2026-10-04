# Stage 12: Comprehensive Dataset Statistics

## 1. Overview Table

| Metric Category | Value | Description |
| :--- | :---: | :--- |
| Total Candidates Discovered | **7,203** | All mutation candidates across structural & literature databases |
| Experimental WT->MUT Structural Pairs | **178** | Empirically determined crystallographic structure pairs |
| - Gold Tier Pairs | **49** | Resolution <= 2.5A, RMSD <= 1.5A, fully intact DNA duplex |
| - Silver Tier Pairs | **91** | Resolution <= 3.0A, RMSD <= 2.5A, standard quality |
| - Bronze Tier Pairs | **37** | Moderate resolution or RMSD, minor DNA irregularities |
| - Rejected Pairs | **1** | Coordinate unaligned or mutation site missing |
| Total Usable Experimental Pairs | **177** | Gold + Silver + Bronze combined |
| Computational Structural Pairs | **2,600** | Modeled mutant structures (auxiliary pretraining only) |
| Affinity-Only Mutation Records | **4,425** | Experimental Delta-Delta-G measurements without mutant structures |
| Pairs with Both Structure + Delta-Delta-G | **24** | Intersecting physical structural changes and thermodynamic affinity |

## 2. Macromolecular Diversity
- Unique Wild-Type PDB Complexes: **60**
- Unique Mutant PDB Complexes: **63**
- Total Unique PDB Entries: **108**
- Unique Biological Mutation Events: **76**
- Multi-Observation Mutation Events: **141**

## 3. Generalization & Sequence Separation
- Pairs in Frozen Stage 10/11 Benchmark A: **26**
- Pairs Homologous to Frozen Benchmark (Quarantined): **4**
- Pairs Strictly <30% Sequence Identity to Frozen Benchmark: **148**
- Pairs Strictly <25% Sequence Identity to Frozen Benchmark: **32**

## 4. Hard Answer to the 2,000-Case Question
**Classification:** `SMALL — between 50 and 249`

Public crystallographic databases contain exactly **178 experimental single-point mutation structure pairs** for protein–DNA complexes. The claim of 2,000 experimental structural pairs is scientifically unachievable from current empirical depositions without counting computational models or scalar affinity records.
