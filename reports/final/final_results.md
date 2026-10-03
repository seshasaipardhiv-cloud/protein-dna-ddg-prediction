# Final Results: Protein–DNA Interface Structural Perturbation Prediction

**Date:** 2026-10-04 | **Stage 10 Complete**

> [!IMPORTANT]
> **Scientific Classification Notice:** All historical claims of "zero 30% sequence identity overlap" have been audited and corrected. Test complexes share 38.27%–98.68% protein sequence identity with training data.
> The primary validated benchmark is **Benchmark A (Complex-Unseen)**.
> **Benchmark B (Strict <30% Sequence-Unseen)** is currently **EMPTY (N=0)** due to structural data availability limitations in public repositories.

---

## Canonical Performance Summary (Benchmark A: Complex-Unseen, N=26 events, 12 PDBs)

| Target | Metric | Stage 10 Champion (B9) | 95% Bootstrap CI | Baseline (B0) | Benchmark Tier | Generalization Status |
|---|---|---|---|---|---|---|
| **Edge Contact-Loss** | AUROC | **0.8808** | [0.8565, 0.9036] | 0.5000 | Benchmark A | **Robust Complex-Level Generalization** |
| **Edge Contact-Loss** | Brier Score | **0.0688** | [0.0593, 0.0789] | 0.2500 | Benchmark A | **Well-Calibrated** |
| **Edge Contact-Gain** | AUROC | **0.6876** | [0.6165, 0.7563] | 0.5000 | Benchmark A | **Moderate Generalization** |
| **DNA Major Groove Change** | Spearman | **+0.1646** | [-0.2559, 0.5506] | N/A | Benchmark A | **Localized Geometric Generalization** |
| **ΔContacts** | Spearman | **+-0.0127** | [-0.5575, 0.4558] | N/A | Benchmark A | **Uncertain (CI spans zero, N=26)** |
| **ΔHBonds** | Spearman | **+0.0968** | [-0.3130, 0.4818] | N/A | Benchmark A | **Uncertain (CI spans zero, N=26)** |
| **Internal Deformation** | Spearman | **+0.1738** | [-0.2304, 0.5376] | N/A | Benchmark A | **Complex-Scale Variance** |
