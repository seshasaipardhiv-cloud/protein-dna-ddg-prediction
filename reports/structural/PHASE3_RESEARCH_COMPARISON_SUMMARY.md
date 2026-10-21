# Phase 3B Research Paper Comparison: Executive Summary

**Repository:** `A:\project`  
**Stage:** Phase 3B Scientific Sign-Off  
**Date:** October 2026  
**Total Papers Audited:** 7  

---

## 1. Categorization Summary

Following the 4-level scientific comparability standard:

| Category | Definition | Paper Count | Audited Papers |
|:---|:---|:---:|:---|
| **Level A — Direct Numerical** | Identical endpoints, units, and compatible validation splits | **0** | *None in literature* |
| **Level B — Partial Comparison** | Overlapping geometric targets, material protocol or dataset differences | **2** | GraphBind (2021), McBride & Tlusty (2023) |
| **Level C — Contextual Comparison** | Related scientific context, distinct endpoint or non-comparable protocol | **3** | PNAbind (2024), DeepPBS (2024), Buel & Walters (2022) |
| **Level D — Not Comparable** | Fundamentally distinct endpoint (e.g. Thermodynamic Free Energy $\Delta\Delta G$) | **2** | mCSM-NA (2017), SSIPe (2020) |

### Complete Audited Paper Roster

| Paper ID | Authors | Year | Venue | Classification |
|:---|:---|:---:|:---|:---:|
| **P01_GraphBind** | Xia et al. | 2021 | *Nucleic Acids Res (Vol. 49, Issue 9, p. e51)* | Level B — Partial Comparison |
| **P02_PNAbind** | Sagendorf et al. | 2024 | *bioRxiv (Preprint)* | Level C — Contextual Comparison |
| **P03_DeepPBS** | Mitra et al. | 2024 | *Nature Methods (Vol. 21, pp. 1678–1688)* | Level C — Contextual Comparison |
| **P04_mCSM_NA** | Pires & Ascher | 2017 | *Nucleic Acids Res (Vol. 45, Issue W1, pp. W241–W246)* | Level D — Not Comparable |
| **P05_Buel_Walters_AF2** | Buel & Walters | 2022 | *Nat Struct Mol Biol (Vol. 29, Issue 1, pp. 1–2)* | Level C — Contextual Comparison |
| **P06_McBride_Tlusty** | McBride et al. | 2023 | *Phys Rev Lett (Vol. 131, p. 218401) / bioRxiv* | Level B — Partial Comparison |
| **P07_SSIPe** | Huang et al. | 2020 | *Bioinformatics (Vol. 36, Issue 8, pp. 2429–2437)* | Level D — Not Comparable |

---

## 2. Core Scientific Findings

1. **No Published Supervised Machine Learning Benchmark for Continuous Protein–DNA Mutation Displacements:**
   In the global literature, **no machine learning method has trained and reported supervised regression for crystallographic atomic coordinate displacements, interface RMSD, or integer contact counts on experimental protein–DNA point mutants under strict grouped cross-validation**.
2. **Strict Separation of Free Energy ($\Delta\Delta G$) vs Geometric Perturbations:**
   Methods like mCSM-NA and SSIPe predict thermodynamic free energy of binding in $\text{kcal/mol}$. These endpoints are thermodynamic scalars, dimensionally and biophysically distinct from physical angstrom displacements (Å) or contact integers. Placing them on a shared ranking axis is scientifically invalid and prohibited.
3. **Homology Generalization Barrier:**
   Both SSIPe and Phase 3 independently demonstrate that strictly eliminating sequence homology causes severe performance drops (~15 points in SSIPe, ~21 points in Phase 3 deformation), highlighting that cross-family generalization is the central bottleneck in structural ML.
4. **Interface $\Delta\text{BSA}$ Proxy Disclosure:**
   $\Delta\text{BSA}$ in Phase 3 is explicitly acknowledged as a contact-scaled area proxy ($35.0\text{ \AA}^2 \times \Delta\text{Contacts}$) designed to eliminate historical asymmetric-unit area artifacts, rather than an independent experimental solvent-accessible surface area calculation.
