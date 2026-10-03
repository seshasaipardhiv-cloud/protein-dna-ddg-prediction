# STAGE 109 — DECISION ANSWERS

## (1) Does Stage76's dev skill survive fold correction, and by how much does it fall?
**NO.** Stage 76's apparent Dev SSE reduction over Stage 66 falls from **-13.49** down to **-5.22** (a **61.3%** collapse). Its 95% complex bootstrap CI shifts from [-30.21, -0.17] (excluding zero) to **[-20.30, +8.19]** (comfortably spanning zero). Between-complex SSE reduction collapses by **91.0%** (from -7.11 to -0.64). The paired difference (Original - Corrected) is dRelErr = -0.0055 [95% CI: -0.0103, -0.0006], confirming that the original gain was an artifact of cross-validation fold mismatch. Furthermore, downstream Stage 97 and Stage 98 produce worse SSE than Stage 76 (+1.69 and +2.47), and because upstream Stage 66 generation is unverified, this -5.22 is an upper bound.

## (2) How many complexes are needed to detect 0.03 and 0.05 improvements, and what is the realistic use of H?
Based on the empirical standard error from paired complex-level bootstrap on 287 complexes (SE_0 = 0.01793):
- **To detect a 0.03 improvement (80% power, alpha=0.05):** **805 complexes** are required.
- **To detect a 0.05 improvement (80% power, alpha=0.05):** **290 complexes** are required.
- **Realistic use of Holdout H:** With only 41 complexes, H has an MDE of **0.1329** (13.3 percentage points) and only **9.21%** power to detect a 0.03 improvement (**18.24%** for 0.05). Another H access **CANNOT answer any useful scientific question** and would irresponsibly burn the final holdout access on statistical noise.

## (3) Does the portable Ridge advantage survive within each source?
**NO.** The portable Ridge advantage over the mean is entirely confined to the Dev cohort:
- On **Dev** (N=1180), Ridge achieves RelErr = 0.9430 vs source mean 1.0047 (dRel = -0.0624 [95% CI: -0.0924, -0.0336], P=100%).
- On **T** (N=661), Raw Ridge achieves RelErr = 1.0373 vs source mean 1.0106 (dRel = +0.0411 [95% CI: -0.0386, +0.1730], P=25.2%), actually performing **worse** than the source mean. When centered by source mean, Ridge achieves RelErr = 1.0061 (dRel = -0.0004 [95% CI: -0.0462, +0.0621]), indistinguishable from the mean.
The portable Ridge advantage **does NOT survive within T**.

## (4) Does the centered variant beat raw Ridge?
**NO.** The within-complex centered Ridge variant achieves RelErr = 0.9873 and within-complex Spearman 0.1940, compared to Raw Ridge's RelErr = 0.9520 and Spearman 0.2006. The paired bootstrap difference (Centered - Raw) is dRelErr = **+0.0352** [95% CI: **+0.0150, +0.0561**], which **strictly excludes zero**. Centering within complexes discards generalizable between-complex baseline offsets, causing a statistically significant degradation in predictive skill (p < 0.001).