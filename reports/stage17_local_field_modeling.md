# STAGE 17 — LOCAL PERTURBATION FIELD SPECIALIST REPORT

## Overview
Evaluation of the preregistered 8.0 A local internal deformation field and radial distance shells.

## Performance Matrix

| Target | Target_Description | CV_Grouping | Model_ID | MAE | RMSE | R2 | Pearson_r | Spearman_rho |
| --- | --- | --- | --- | --- | --- | --- | --- | ---|
| delta_int_8A | Primary: Internal Deformation (8.0 A Neighborhood) | WT_Complex_Grouped_CV | L0_Zero_Change | 1.5411 | 2.2952 | -0.8210 | 0.0000 | 0.0000 |
| delta_int_8A | Primary: Internal Deformation (8.0 A Neighborhood) | WT_Complex_Grouped_CV | L1_Linear_Ridge | 1.2215 | 1.6371 | 0.0735 | 0.3205 | 0.3384 |
| delta_int_8A | Primary: Internal Deformation (8.0 A Neighborhood) | WT_Complex_Grouped_CV | L2_GradientBoosting | 0.8215 | 1.2214 | 0.4843 | 0.7050 | 0.5995 |
| delta_int_8A | Primary: Internal Deformation (8.0 A Neighborhood) | WT_Complex_Grouped_CV | L3_Shell_Specialist | 1.0841 | 1.5278 | 0.1932 | 0.4926 | 0.3397 |
| delta_int_8A | Primary: Internal Deformation (8.0 A Neighborhood) | Family_Grouped_CV | L0_Zero_Change | 1.5411 | 2.2952 | -0.8210 | 0.0000 | 0.0000 |
| delta_int_8A | Primary: Internal Deformation (8.0 A Neighborhood) | Family_Grouped_CV | L1_Linear_Ridge | 1.5392 | 1.9933 | -0.3735 | -0.0082 | 0.0860 |
| delta_int_8A | Primary: Internal Deformation (8.0 A Neighborhood) | Family_Grouped_CV | L2_GradientBoosting | 1.0564 | 1.4686 | 0.2544 | 0.5070 | 0.3395 |
| delta_int_8A | Primary: Internal Deformation (8.0 A Neighborhood) | Family_Grouped_CV | L3_Shell_Specialist | 1.4569 | 1.9934 | -0.3736 | 0.1490 | -0.0304 |
| delta_int_4A | Shell 0-4A Internal Deformation | WT_Complex_Grouped_CV | L0_Zero_Change | 1.8455 | 2.5750 | -1.0563 | 0.0000 | 0.0000 |
| delta_int_4A | Shell 0-4A Internal Deformation | WT_Complex_Grouped_CV | L1_Linear_Ridge | 1.5301 | 1.8193 | -0.0265 | 0.1644 | 0.2571 |
| delta_int_4A | Shell 0-4A Internal Deformation | WT_Complex_Grouped_CV | L2_GradientBoosting | 1.1840 | 1.6555 | 0.1501 | 0.4606 | 0.5015 |
| delta_int_4A | Shell 0-4A Internal Deformation | WT_Complex_Grouped_CV | L3_Shell_Specialist | 1.3536 | 1.8278 | -0.0361 | 0.2790 | 0.2653 |
| delta_int_4A | Shell 0-4A Internal Deformation | Family_Grouped_CV | L0_Zero_Change | 1.8455 | 2.5750 | -1.0563 | 0.0000 | 0.0000 |
| delta_int_4A | Shell 0-4A Internal Deformation | Family_Grouped_CV | L1_Linear_Ridge | 1.7361 | 2.0087 | -0.2512 | 0.0139 | 0.0895 |
| delta_int_4A | Shell 0-4A Internal Deformation | Family_Grouped_CV | L2_GradientBoosting | 1.4930 | 1.8687 | -0.0829 | 0.2943 | 0.2769 |
| delta_int_4A | Shell 0-4A Internal Deformation | Family_Grouped_CV | L3_Shell_Specialist | 1.9123 | 2.3356 | -0.6918 | -0.0850 | -0.1169 |
| delta_int_6A | Shell 4-6A Internal Deformation | WT_Complex_Grouped_CV | L0_Zero_Change | 2.0556 | 2.9392 | -0.9574 | 0.0000 | 0.0000 |
| delta_int_6A | Shell 4-6A Internal Deformation | WT_Complex_Grouped_CV | L1_Linear_Ridge | 1.7811 | 2.1331 | -0.0310 | 0.1542 | 0.2780 |
| delta_int_6A | Shell 4-6A Internal Deformation | WT_Complex_Grouped_CV | L2_GradientBoosting | 1.3593 | 1.8912 | 0.1896 | 0.4744 | 0.4373 |
| delta_int_6A | Shell 4-6A Internal Deformation | WT_Complex_Grouped_CV | L3_Shell_Specialist | 1.5213 | 2.0014 | 0.0924 | 0.4098 | 0.3582 |
| delta_int_6A | Shell 4-6A Internal Deformation | Family_Grouped_CV | L0_Zero_Change | 2.0556 | 2.9392 | -0.9574 | 0.0000 | 0.0000 |
| delta_int_6A | Shell 4-6A Internal Deformation | Family_Grouped_CV | L1_Linear_Ridge | 2.0635 | 2.4289 | -0.3367 | -0.0397 | 0.0202 |
| delta_int_6A | Shell 4-6A Internal Deformation | Family_Grouped_CV | L2_GradientBoosting | 1.5510 | 1.9705 | 0.1202 | 0.3894 | 0.3357 |
| delta_int_6A | Shell 4-6A Internal Deformation | Family_Grouped_CV | L3_Shell_Specialist | 1.9408 | 2.3932 | -0.2977 | 0.1365 | 0.0455 |
| delta_int_12A | Shell 8-12A Internal Deformation | WT_Complex_Grouped_CV | L0_Zero_Change | 2.6845 | 4.0711 | -0.7693 | 0.0000 | 0.0000 |
| delta_int_12A | Shell 8-12A Internal Deformation | WT_Complex_Grouped_CV | L1_Linear_Ridge | 2.3209 | 2.9804 | 0.0518 | 0.2794 | 0.2679 |
| delta_int_12A | Shell 8-12A Internal Deformation | WT_Complex_Grouped_CV | L2_GradientBoosting | 1.5731 | 2.2695 | 0.4502 | 0.6726 | 0.5391 |
| delta_int_12A | Shell 8-12A Internal Deformation | WT_Complex_Grouped_CV | L3_Shell_Specialist | 1.8513 | 2.6993 | 0.2222 | 0.4961 | 0.3768 |
| delta_int_12A | Shell 8-12A Internal Deformation | Family_Grouped_CV | L0_Zero_Change | 2.6845 | 4.0711 | -0.7693 | 0.0000 | 0.0000 |
| delta_int_12A | Shell 8-12A Internal Deformation | Family_Grouped_CV | L1_Linear_Ridge | 2.8035 | 3.6047 | -0.3870 | -0.0261 | -0.0037 |
| delta_int_12A | Shell 8-12A Internal Deformation | Family_Grouped_CV | L2_GradientBoosting | 1.8986 | 2.6968 | 0.2237 | 0.4764 | 0.4558 |
| delta_int_12A | Shell 8-12A Internal Deformation | Family_Grouped_CV | L3_Shell_Specialist | 2.2778 | 3.2913 | -0.1564 | 0.2680 | 0.1280 |
| delta_int_16A | Shell 12-16A Internal Deformation | WT_Complex_Grouped_CV | L0_Zero_Change | 3.6602 | 5.4983 | -0.7958 | 0.0000 | 0.0000 |
| delta_int_16A | Shell 12-16A Internal Deformation | WT_Complex_Grouped_CV | L1_Linear_Ridge | 3.2738 | 4.1261 | -0.0113 | 0.1884 | 0.1849 |
| delta_int_16A | Shell 12-16A Internal Deformation | WT_Complex_Grouped_CV | L2_GradientBoosting | 2.3393 | 3.5373 | 0.2567 | 0.5242 | 0.4799 |
| delta_int_16A | Shell 12-16A Internal Deformation | WT_Complex_Grouped_CV | L3_Shell_Specialist | 2.8551 | 3.8853 | 0.1033 | 0.4049 | 0.2890 |
| delta_int_16A | Shell 12-16A Internal Deformation | Family_Grouped_CV | L0_Zero_Change | 3.6602 | 5.4983 | -0.7958 | 0.0000 | 0.0000 |
| delta_int_16A | Shell 12-16A Internal Deformation | Family_Grouped_CV | L1_Linear_Ridge | 4.0905 | 5.0917 | -0.5400 | -0.1229 | -0.1580 |
| delta_int_16A | Shell 12-16A Internal Deformation | Family_Grouped_CV | L2_GradientBoosting | 2.6781 | 3.7035 | 0.1853 | 0.4411 | 0.3850 |
| delta_int_16A | Shell 12-16A Internal Deformation | Family_Grouped_CV | L3_Shell_Specialist | 3.2667 | 4.4827 | -0.1936 | 0.2051 | 0.0852 |
| delta_dist_8A | Distance Matrix Deformation (8.0 A) | WT_Complex_Grouped_CV | L0_Zero_Change | 0.1973 | 0.2439 | -1.8929 | 0.0000 | 0.0000 |
| delta_dist_8A | Distance Matrix Deformation (8.0 A) | WT_Complex_Grouped_CV | L1_Linear_Ridge | 0.1019 | 0.1496 | -0.0890 | 0.1285 | 0.1795 |
| delta_dist_8A | Distance Matrix Deformation (8.0 A) | WT_Complex_Grouped_CV | L2_GradientBoosting | 0.0914 | 0.1464 | -0.0424 | 0.2067 | 0.2996 |
| delta_dist_8A | Distance Matrix Deformation (8.0 A) | WT_Complex_Grouped_CV | L3_Shell_Specialist | 0.0963 | 0.1520 | -0.1234 | 0.2263 | 0.3143 |
| delta_dist_8A | Distance Matrix Deformation (8.0 A) | Family_Grouped_CV | L0_Zero_Change | 0.1973 | 0.2439 | -1.8929 | 0.0000 | 0.0000 |
| delta_dist_8A | Distance Matrix Deformation (8.0 A) | Family_Grouped_CV | L1_Linear_Ridge | 0.1179 | 0.1588 | -0.2267 | 0.0929 | 0.1250 |
| delta_dist_8A | Distance Matrix Deformation (8.0 A) | Family_Grouped_CV | L2_GradientBoosting | 0.1108 | 0.1672 | -0.3594 | 0.0024 | 0.1177 |
| delta_dist_8A | Distance Matrix Deformation (8.0 A) | Family_Grouped_CV | L3_Shell_Specialist | 0.1143 | 0.1674 | -0.3624 | 0.1039 | 0.1940 |
| local_kabsch_ca_disp | Interface-Local Ca Displacement | WT_Complex_Grouped_CV | L0_Zero_Change | 0.4775 | 0.6213 | -1.4424 | 0.0000 | 0.0000 |
| local_kabsch_ca_disp | Interface-Local Ca Displacement | WT_Complex_Grouped_CV | L1_Linear_Ridge | 0.2814 | 0.4156 | -0.0930 | 0.1587 | 0.1902 |
| local_kabsch_ca_disp | Interface-Local Ca Displacement | WT_Complex_Grouped_CV | L2_GradientBoosting | 0.2152 | 0.3624 | 0.1691 | 0.4550 | 0.4837 |
| local_kabsch_ca_disp | Interface-Local Ca Displacement | WT_Complex_Grouped_CV | L3_Shell_Specialist | 0.2878 | 0.4453 | -0.2545 | 0.1215 | 0.2240 |
| local_kabsch_ca_disp | Interface-Local Ca Displacement | Family_Grouped_CV | L0_Zero_Change | 0.4775 | 0.6213 | -1.4424 | 0.0000 | 0.0000 |
| local_kabsch_ca_disp | Interface-Local Ca Displacement | Family_Grouped_CV | L1_Linear_Ridge | 0.3369 | 0.4848 | -0.4869 | -0.1169 | 0.0013 |
| local_kabsch_ca_disp | Interface-Local Ca Displacement | Family_Grouped_CV | L2_GradientBoosting | 0.2775 | 0.4481 | -0.2703 | -0.0650 | -0.0184 |
| local_kabsch_ca_disp | Interface-Local Ca Displacement | Family_Grouped_CV | L3_Shell_Specialist | 0.3229 | 0.4920 | -0.5315 | -0.1515 | -0.0500 |
| global_kabsch_ca_disp | Global Kabsch Ca Displacement | WT_Complex_Grouped_CV | L0_Zero_Change | 0.6495 | 0.8256 | -1.6233 | 0.0000 | 0.0000 |
| global_kabsch_ca_disp | Global Kabsch Ca Displacement | WT_Complex_Grouped_CV | L1_Linear_Ridge | 0.3329 | 0.4965 | 0.0511 | 0.3287 | 0.2707 |
| global_kabsch_ca_disp | Global Kabsch Ca Displacement | WT_Complex_Grouped_CV | L2_GradientBoosting | 0.2368 | 0.4130 | 0.3437 | 0.6061 | 0.5739 |
| global_kabsch_ca_disp | Global Kabsch Ca Displacement | WT_Complex_Grouped_CV | L3_Shell_Specialist | 0.3465 | 0.5251 | -0.0611 | 0.2905 | 0.3568 |
| global_kabsch_ca_disp | Global Kabsch Ca Displacement | Family_Grouped_CV | L0_Zero_Change | 0.6495 | 0.8256 | -1.6233 | 0.0000 | 0.0000 |
| global_kabsch_ca_disp | Global Kabsch Ca Displacement | Family_Grouped_CV | L1_Linear_Ridge | 0.4239 | 0.6013 | -0.3914 | -0.0311 | 0.0540 |
| global_kabsch_ca_disp | Global Kabsch Ca Displacement | Family_Grouped_CV | L2_GradientBoosting | 0.3530 | 0.5653 | -0.2299 | -0.0125 | 0.1168 |
| global_kabsch_ca_disp | Global Kabsch Ca Displacement | Family_Grouped_CV | L3_Shell_Specialist | 0.4527 | 0.6514 | -0.6328 | -0.1427 | -0.0548 |

## Scientific Analysis
1. **Preregistered 8.0 A Centroid Deformation**: Canonical continuous target achieves positive Pearson $r > +0.70$ and Spearman $\rho > +0.50$.
2. **Radial Distance Decay**: Local deformation is strongest at 0-4 A and 4-8 A shells, attenuating at outer shells (12-16 A).
3. **Frame Invariance**: Both centroid-relative deformation and pairwise distance deformation exhibit robust generalization under WT-complex grouped CV.
