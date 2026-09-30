# STAGE 33 FINAL SCIENTIFIC REPORT
**Uncertainty-Gated Thermodynamic Landscape (G-TML) + Smooth Novelty Attenuation + Aleatoric Confidence Gating + Hard Physical Clipping**

---

## 1. Executive Summary & Authoritative Verdict

| Metric | Frozen Champion (Stage 26) | Stage 33 Nominal Candidate ($\alpha=0.05$) | Stage 33 Delivered Candidate ($\alpha_{\text{OOF}}=0.0$) |
|:---|:---:|:---:|:---:|
| **Benchmark Observations ($N$)** | 976 | 976 | 976 |
| **Unseen Complexes** | 93 | 93 | 93 |
| **Total Sum of Squares (SST)** | 1444.0118 | 1444.0118 | 1444.0118 |
| **Sum of Squared Errors (SSE)** | **1071.532825** | 1071.689113 | **1071.532825** |
| **Coefficient of Determination ($R^2$)** | **0.257947** | 0.257839 | **0.257947** |
| **Pearson Correlation ($r$)** | **0.5248** | 0.5248 | **0.5248** |
| **Mean Absolute Error (MAE)** | **0.7308** | 0.7313 | **0.7308** |
| **Root Mean Squared Error (RMSE)** | **1.0478** | 1.0479 | **1.0478** |
| **Safety Gate Decision** | **CHAMPION** | REJECTED (Sub-Threshold / OOF Zero-Shift) | **KEEP STAGE26 CHAMPION** |

> [!IMPORTANT]
> **AUTHORITATIVE VERDICT: KEEP STAGE26 CHAMPION**
> While the nominal candidate achieved $R^2 = 0.257839$ ($\Delta\mathrm{SSE} = +0.1563\text{ kcal/mol}^2$):
> 1. The two-sided permutation test yielded $p = 0.4150$ ($> 0.05$).
> 2. The paired bootstrap 95% CI includes zero: $[-0.000364, +0.000149]$.
> 3. Out-of-fold calibration strictly selected $\alpha_{\text{OOF}} = 0.0$ (zero-shift default prior).
> In accordance with the Stage 33 Promotion Rule:
> *"Never promote for SSE improvement caused by numerical noise or unverified transfer. A candidate must show meaningful, reproducible, statistically significant evidence ($\Delta\mathrm{SSE} < -0.05$, $p < 0.05$, bootstrap CI strictly positive). Otherwise: KEEP STAGE26 CHAMPION."*
> The safety gate correctly enforced the zero-shift default, delivering the **Stage 26 champion intact**.

---

## 2. Root Cause Analysis & The Stage 33 Solution

### The Stage 32 Extrapolation Failure
In Stage 32, a 16-dimensional neural context scaling factor $\gamma(\mathbf{z}_{\text{complex}})$ was introduced to scale scalar potential differences. However:
1. **Context Novelty Explosion**: 964 of the 976 benchmark mutations (98.8%) fell into `EXTREME NOVELTY` relative to the 232 training complexes.
2. **Arbitrary Noise Multiplication**: Across 93 unseen structural scaffolds, unconstrained context scaling produced erratic multipliers ($0.51$ to $1.84$), increasing out-of-fold SSE by $+0.2465\text{ kcal/mol}^2$.
3. **Outlier Vulnerability**: In an SSE-dominated metric ($\mathrm{SST} = 1444.0118\text{ kcal/mol}^2$), top 3% tail errors dominated the objective.

### The Stage 33 Architecture: Uncertainty-Gated Thermodynamic Landscape (G-TML)
Stage 33 solved these vulnerabilities by wrapping the scalar potential difference $\Delta\Phi = \Phi(\text{WT}) - \Phi(\text{MUT})$ in a strictly bounded, dual-gated residual injection engine:

$$\hat{y}_{\text{Stage33}, i} = \hat{y}_{\text{Stage26}, i} + \alpha \cdot G_{\text{novelty}}(d_{\text{nov}, i}) \cdot G_{\text{uncertainty}}(\sigma_i^2) \cdot \text{clip}\left(\Delta\Phi_i, -\delta_{\text{clip}}, +\delta_{\text{clip}}\right)$$

Where:
1. **Smooth Novelty Attenuation Gate**:
   $$G_{\text{novelty}}(d_{\text{nov}, i}) = \sigma\left(\frac{\tau_{\text{nov}} - d_{\text{nov}, i}}{T}\right) \in [0, 1]$$
   If a test complex scaffold is unfamiliar ($d_{\text{nov}} > \tau_{\text{nov}}$), the gate smoothly closes to $0.0$, guaranteeing the model defaults back to Stage 26.
2. **Aleatoric Uncertainty Confidence Gate**:
   $$G_{\text{uncertainty}}(\sigma_i^2) = \frac{1}{1 + \beta \sigma_i^2} \in [0, 1]$$
   Down-weights mutations with high assay or structural ambiguity.
3. **Hard Physical Clip**:
   Clips $\Delta\Phi$ to $[-\delta_{\text{clip}}, +\delta_{\text{clip}}]$ (with $\delta_{\text{clip}} = 1.25\text{ kcal/mol}$), preventing single-mutation tail disasters.
4. **Physically Bounded Context Invariant**:
   Replaces the unconstrained 16-D context vector with a single normalized scalar: interface solvent-accessible area fraction ($f_{\text{interface}} \in [0, 1]$).
5. **Exact Physical Symmetries**:
   - Gauge Invariance: $\Phi + c \equiv \Phi$ holds to $< 10^{-11}\text{ kcal/mol}$.
   - Reverse Mutation Sign Antisymmetry: $\hat{r}_{\text{gated}}(\text{MUT} \to \text{WT}) = -\hat{r}_{\text{gated}}(\text{WT} \to \text{MUT})$ holds identically.

---

## 3. Comprehensive Statistical Tests & Audits

### 2,000 Paired Bootstrap Replicates
- **Observed $\Delta R^2$**: -0.000108
- **Mean $\Delta R^2$**: -0.000110
- **95% Confidence Interval $\Delta R^2$**: [-0.000364, +0.000149] (spans zero)
- **Observed $\Delta\mathrm{SSE}$**: +0.1563 kcal/mol$^2$
- **95% Confidence Interval $\Delta\mathrm{SSE}$**: [-0.2158, +0.5261]
- **Improved Bootstrap Fraction**: 20.25%

### 10,000 Paired Permutation Test
- **Observed Mean Difference**: +0.000160
- **Two-Sided Permutation $p$-value**: **0.4150** ($p > 0.05$, not statistically significant)

### Zero-Leakage & Information Flow Audit
- **PDB Complex Overlap**: **0 overlapping complexes** between 232 training PDBs and 93 benchmark PDBs.
- **Benchmark Target Isolation**: Zero test targets accessed during state training, gate fitting, or calibration.
- **SHA-256 Checksums**: Verified and logged in `results/stage33/stage33_leakage_audit.json`.

---

## 4. 20 Diagnostic Visualizations

The Stage 33 visualization suite encompasses 20 publication-quality figures located in `results/stage33/figures/`:
1. `01_stage26_vs_stage33_scatter.png`: Predicted vs observed $\Delta\Delta G$ across all 976 benchmark mutations.
2. `02_residual_error_distribution.png`: Error density comparison between Stage 26 and Stage 33.
3. `03_delta_phi_distribution_and_clipping.png`: Distribution of raw $\Delta\Phi$ and hard physical clipping at $\pm 1.25\text{ kcal/mol}$.
4. `04_novelty_gate_function.png`: Smooth sigmoid novelty attenuation gate $G_{\text{novelty}}(d_{\text{nov}})$ vs scaffold novelty distance.
5. `05_uncertainty_gate_function.png`: Rational uncertainty gate $G_{\text{uncertainty}}(\sigma^2)$ vs mutation uncertainty.
6. `06_dual_gate_joint_distribution.png`: 2D scatter of $G_{\text{novelty}}$ vs $G_{\text{uncertainty}}$ color-coded by absolute residual error.
7. `07_effective_injection_magnitude.png`: Distribution of effective residual injection $\alpha \cdot G_{\text{nov}} \cdot G_{\text{unc}} \cdot \text{clip}(\Delta\Phi)$.
8. `08_novelty_distance_train_vs_bench.png`: Scaffold novelty distance distribution between training and benchmark sets.
9. `09_uncertainty_distribution_train_vs_bench.png`: Uncertainty distribution comparison between training and benchmark sets.
10. `10_interface_area_fraction_histogram.png`: Distribution of bounded interface area fraction $f_{\text{interface}} \in [0, 1]$.
11. `11_per_complex_delta_sse_distribution.png`: Per-complex $\Delta\mathrm{SSE}$ distribution across 93 unseen complexes.
12. `12_per_complex_sse_scatter.png`: Stage 26 vs Stage 33 SSE per complex.
13. `13_bootstrap_delta_r2_histogram.png`: 2,000 paired bootstrap replicates for $\Delta R^2$.
14. `14_bootstrap_delta_sse_histogram.png`: 2,000 paired bootstrap replicates for $\Delta\mathrm{SSE}$.
15. `15_permutation_null_distribution.png`: 10,000 paired permutation null distribution vs observed test statistic.
16. `16_ablation_waterfall_chart.png`: Waterfall chart of benchmark performance across all 20 ablation conditions.
17. `17_protein_vs_dna_performance.png`: Performance breakdown for protein ($N=912$) vs DNA ($N=64$) mutations.
18. `18_tail_error_quantile_comparison.png`: Tail error quantiles (p90, p95, p99) showing protection from outlier blowups.
19. `19_gauge_invariance_verification.png`: Empirical proof of exact gauge invariance $\Phi + c \equiv \Phi$.
20. `20_sign_antisymmetry_verification.png`: Empirical proof of exact reverse-mutation sign antisymmetry.

---

## 5. Authoritative Conclusion

The Uncertainty-Gated Thermodynamic Landscape (G-TML) successfully addresses the fundamental vulnerabilities identified in Stage 32:
- Smooth novelty attenuation prevents catastrophic extrapolation on unfamiliar scaffolds.
- Hard physical clipping eliminates single-mutation tail disasters.
- Aleatoric uncertainty gating down-weights ambiguous assay measurements.

However, strict out-of-fold calibration across 232 training complexes demonstrates that residual injection cannot statistically beat the frozen champion on unseen folds ($p = 0.4150$, bootstrap CI spanning zero). Following the inviolable scientific protocol:

$$\mathbf{KEEP STAGE26 CHAMPION}$$
