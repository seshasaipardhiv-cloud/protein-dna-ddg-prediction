# STAGE 5 — TARGET NOISE AUDIT AND MEASUREMENT-RESOLUTION ANALYSIS

## 1. Executive Summary
Experimental X-ray crystallographic structures inherently exhibit coordinate uncertainty (~0.2-0.3 Å at typical 2.0-2.8 Å resolution).
Treating sub-0.25 Å variations as deterministic physical perturbations injects high-frequency thermal and fitting noise into continuous regression models.

## 2. Experimental Target Noise Breakdown

| noise_band | dev_ca_count | dev_ca_pct | dev_lrmsd_count | dev_lrmsd_pct | dev_global_count | dev_global_pct | test_ca_count | test_ca_pct | test_lrmsd_count | test_lrmsd_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| < 0.25 A | 28 | 18.4211 | 32 | 21.9178 | 41 | 26.9737 | 2 | 7.6923 | 1 | 5.2632 |
| 0.25 - 0.50 A | 45 | 29.6053 | 39 | 26.7123 | 34 | 22.3684 | 4 | 15.3846 | 3 | 15.7895 |
| 0.50 - 1.00 A | 50 | 32.8947 | 21 | 14.3836 | 27 | 17.7632 | 9 | 34.6154 | 6 | 31.5789 |
| > 1.00 A | 29 | 19.0789 | 54 | 36.9863 | 50 | 32.8947 | 11 | 42.3077 | 9 | 47.3684 |

## 3. Threshold Sensitivity Analysis (Development Cohort)

| threshold_A | pert_fraction | non_pert_fraction | signal_to_noise_ratio |
| --- | --- | --- | --- |
| 0.1000 | 0.9868 | 0.0132 | 74.9943 |
| 0.2000 | 0.9211 | 0.0789 | 11.6665 |
| 0.2500 | 0.8158 | 0.1842 | 4.4285 |
| 0.3000 | 0.7237 | 0.2763 | 2.6190 |
| 0.4000 | 0.6250 | 0.3750 | 1.6667 |
| 0.5000 | 0.5197 | 0.4803 | 1.0822 |
| 0.6000 | 0.4276 | 0.5724 | 0.7471 |
| 0.7500 | 0.2829 | 0.7171 | 0.3945 |
| 1.0000 | 0.1908 | 0.8092 | 0.2358 |
| 1.2500 | 0.1382 | 0.8618 | 0.1603 |
| 1.5000 | 0.1053 | 0.8947 | 0.1176 |

## 4. Scientific Recommendations for Modeling
1. **Coordinate Uncertainty Floor (< 0.25 Å)**: Approximately 18.4% of experimental development pairs exhibit CA displacement < 0.25 Å. These represent either true rigid conservation or coordinate noise.
2. **Subtle Fluctuation (0.25 - 0.50 Å)**: Accounts for 29.6% of mutations, representing conservative side-chain repacking with minimal backbone deflection.
3. **Definite Perturbation (>= 0.50 Å)**: 52.0% of experimental mutations displace the CA backbone by >= 0.50 Å, representing genuine structural responses.
4. **Hurdle Modeling Rationale**: Because 48.0% of mutations experience negligible/subtle movement (< 0.50 Å), fitting a single Gaussian regression model forces it to regress towards the noise floor. A Hurdle Model (Classification of meaningful perturbation followed by conditional magnitude regression) is scientifically justified.
