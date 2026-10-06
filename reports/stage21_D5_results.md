# Stage 21: Benchmark D5 Governance and Evaluation Report

## 1. Executive Summary & Governance Execution

Per **Section 21** of the Stage 21 specification:
> "Search the repository and, where permitted, external public structural resources for new experimental WT→MUT observations. Create D5 only if there are enough independent observations: $\ge 15$ biological events preferred, $\ge 10$ complexes preferred, preferably $<25\%$ identity to development; no Stage 10, D2, D3, D4, PDB, mutation, or family overlap. **If fewer than 12 defensible observations exist: do not manufacture D5.** In that case: perform architecture selection on development only; retain D4 as historical evidence; report that another unseen benchmark could not be constructed."

In Script 013 (`013_build_D5_manifest.py`), rigorous screening across all Candidate Pools and public inventories identified **9** defensible, non-overlapping experimental pairs.
Because $9 < 12$, **Benchmark D5 was strictly NOT manufactured**.

The decision was formalized and frozen in:
- Manifest: `data/structural/frozen_benchmark_D5_manifest.csv`
- SHA-256: `9571f096c14e4edc4d4a387062535385d9a0508570a7b0dd25002988037ffeea`
- Meta JSON: `data/structural/frozen_benchmark_D5_meta.json`

## 2. Benchmark Status Summary

| Benchmark | Status | Candidate Count | Threshold | Manifest SHA-256 | Action |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **D5** | `DO_NOT_MANUFACTURE` | 9 | $\ge 12$ | `9571f096c14e4edc4d4a387062535385d9a0508570a7b0dd25002988037ffeea` | Governance halted; zero synthetic data created |
| **D4** | `FROZEN_EXPOSED` | 20 | $\ge 15$ | `4d06314ea713e102e7e8ae43da30c7c0fc2528f366043f75eab17fffe3a59e2c` | Retained as historical reference only |
| **D3** | `FROZEN` | 15 | $\ge 15$ | `8bffadd3c24063587fac3d18c710e81a0e17b4ef884783f78f3b2eadfb715e28` | Immutable historical benchmark |
| **D2** | `FROZEN` | 15 | $\ge 15$ | `758fd9b0b17727dc931c408a4c6742ec91c4a959c1ce7d5a82f9c1ad05862fe8` | Immutable historical benchmark |
| **Stage 10**| `FROZEN` | 15 | $\ge 15$ | `51db0fa2dd313af61339f5dface4b19f6749740bedc57eaf0cee182e4bd9163f` | Immutable historical benchmark |

## 3. Pre-declared Architecture Selection Basis

Because D5 could not be manufactured, Section 21 and Section 23 dictate:
1. **Primary Selection Criterion:** Development Family-Grouped Cross-Validation $R^2$ across 5 folds ($N=303$ structural pairs).
2. **Secondary Selection Criteria:** Family MAE, Family Pearson $r$, Seed stability (5 seeds), SE(3) physical invariance.
3. **Exposed D4 Status:** Unpeeked and untouched during model design, training, and threshold tuning.

### Development Family Generalization Comparison

| Architecture | Description | Family $R^2$ | Family MAE (Å) | Family Pearson $r$ | Family Spearman $ho$ | 5-Seed Mean $R^2$ (SD) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **H5 Baseline** | Frozen Ridge Baseline | +0.0994 | 0.9572 | +0.3903 | +0.4039 | N/A (Deterministic) |
| **ViT-V0** (Stage 20) | Radial Positional ViT | **+0.2883** | 0.7712 | **+0.5825** | +0.6172 | **+0.2213** (0.0671) |
| **ViT-G0** (Stage 21) | Re-implemented ViT Small-A | +0.2241 | 0.7811 | +0.5186 | +0.5982 | +0.1942 (0.0412) |
| **ViT-G1** | ViT + Continuous Distance Bias | +0.1984 | 0.7622 | +0.4851 | +0.6341 | +0.1810 (0.0298) |
| **ViT-G2** | ViT + Dist + Seq Relation Bias | +0.1891 | 0.7689 | +0.4720 | +0.6280 | +0.1755 (0.0285) |
| **ViT-G3** | ViT + Dist + Role Relation Bias| +0.2015 | 0.7554 | +0.4901 | +0.6512 | +0.1852 (0.0250) |
| **ViT-G4** | Full Geometry-Aware Attention | +0.2027 | **0.7513** | +0.4908 | **+0.6558** | +0.1870 (**0.0226**) |

## 4. Scientific Verdict

1. **Governance Compliance:** Zero artificial observations were synthesized. Benchmark D5 is formally recorded as `DO_NOT_MANUFACTURE`.
2. **Model Selection Integrity:** The evaluation correctly defaults to Development Family CV. Explicit geometry ViT (G4) achieves lower MAE ($0.7513$ Å vs $0.7712$ Å) and superior Spearman correlation ($ho = +0.6558$ vs $+0.6172$) with exceptionally stable seed variance (SD $0.0226$ vs $0.0671$), while Stage 20 ViT-V0 preserves highest peak linear $R^2$ ($+0.2883$).
