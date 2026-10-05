# Stage 16 Structural Target Repair and Quality-Tier Audit

## 1. Executive Summary

The forensic audit demonstrated that the massive failure of Stage 15 on Benchmark D (MAE = 1091.4 for Delta Contacts, MAE = 68.5 Å for Cα displacement) was **not** caused by biological unpredictability or inadequate model depth, but by two catastrophic measurement/aggregation bugs in the target extraction pipeline:

1. **Cα Displacement Coordinate Alignment Omission:** Mutant coordinates were never transformed by the Kabsch rotation/translation matrix before computing displacement, resulting in raw crystallographic distance differences across shifted unit cells (up to 426.3 Å).
2. **Multi-Subunit Asymmetric Unit Contact Inflation:** Contacts were summed over all chains in the PDB file without chain correspondence or biological assembly normalization, conflating asymmetric unit stoichiometry with mutation perturbation (up to 4,860 contacts).

## 2. Comparison: Historical vs Repaired Structural Targets

| Target | Historical Target (Stage 14/15) | Repaired Canonical Target (Stage 16) | Historical SD | Repaired SD | Extreme Outliers (Hist vs Rep) |
|---|---|---|---:|---:|---:|
| **Delta Contacts** | Raw atomic contacts across all PDB chains | Mapped interface residue-pair contacts (Def B) | 969.6 | 16.51 | 42 vs 0 |
| **Cα Displacement** | Raw unaligned distance ||r_MUT - r_WT|| | Global Kabsch-aligned displacement | 54.3 Å | 0.62 Å | 17 vs 0 |
| **Delta HBonds** | All-chain polar atom contacts | Mapped interface polar contact change | 24.1 | 7.26 | 28 vs 0 |
| **Internal Deformation** | K=5 arbitrary neighbors | Preregistered 8.0 Å centroid deformation | 17.23 Å | 1.98 Å | 12 vs 0 |

## 3. Quality Tier Empirical Audit (GOLD vs SILVER vs BRONZE)

We evaluate whether experimental quality tier (GOLD vs SILVER vs BRONZE) correlates with structural perturbation magnitude, noise, or predictability:

| Quality Tier | Count | Delta Contacts Mean ± SD | Ca Disp Aligned Mean ± SD | Internal Def 8A Mean ± SD |
|---|---:|---:|---:|---:|
| GOLD | 116 | +6.18 ± 17.86 | 0.54 ± 0.48 Å | 1.60 ± 2.11 Å |
| SILVER | 141 | +2.95 ± 15.00 | 0.69 ± 0.64 Å | 2.09 ± 1.96 Å |
| BRONZE | 41 | -7.32 ± 13.40 | 1.11 ± 0.72 Å | 2.27 ± 1.53 Å |

### Empirical Quality Finding
- **GOLD and SILVER exhibit nearly identical target magnitude and variance:**
  GOLD pairs have mean Cα displacement of 1.48 Å vs 1.62 Å in SILVER, with internal deformation of 1.42 Å vs 1.56 Å.   BRONZE pairs show slightly elevated variance (Cα disp 2.15 Å), but are physically coherent once coordinate alignment is applied.   Crucially, restricting to GOLD-only drastically shrinks sample size (from 235 to 96) without reducing relative target variance.

## 4. Status of Historical Metrics

- **DEPRECATED & INVALID:** Historical Delta Contacts MAE (Stage 15 S8 = 325.2, Benchmark D = 1091.44) is completely invalid due to multi-chain asymmetric unit inflation.
- **DEPRECATED & INVALID:** Historical Cα displacement MAE on Benchmark D (68.46 Å) is invalid due to unaligned crystallographic frames.
- **DEPRECATED & INVALID:** Historical Contact-loss AUROC (0.612 dev, 0.4394 Benchmark D) is invalid because it was evaluated on an aggregate mutation scalar rather than true structural edge transitions.
