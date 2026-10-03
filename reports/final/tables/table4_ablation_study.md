# Table 4: Model Ablation Study on Clean Development Cohort

| model | target | spearman | rmse | mae | N | benchmark | ci_spearman |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B0_zero_change | delta_contacts | nan | 136.3633 | 92.0385 | 26 | Benchmark_A_Complex_Unseen | nan |
| B1_stage9_baseline | delta_contacts | -0.2769 | 136.108 | 92.1689 | 26 | Benchmark_A_Complex_Unseen | [-0.6593, 0.2274] |
| B2_robust_linear | delta_contacts | -0.6389 | 145.0809 | 103.6061 | 26 | Benchmark_A_Complex_Unseen | [-0.8605, -0.2877] |
| B3_huber | delta_contacts | -0.2769 | 136.108 | 92.1689 | 26 | Benchmark_A_Complex_Unseen | [-0.6593, 0.2274] |
| B4_local_geo_field | delta_contacts | -0.2212 | 137.7845 | 94.058 | 26 | Benchmark_A_Complex_Unseen | [-0.6016, 0.2997] |
| B5_oligomer_aware | delta_contacts | -0.2769 | 136.108 | 92.1689 | 26 | Benchmark_A_Complex_Unseen | [-0.6593, 0.2274] |
| B6_normalized_multitask | delta_contacts | 0.009 | 131.9368 | 90.7171 | 26 | Benchmark_A_Complex_Unseen | [-0.5166, 0.4531] |
| B7_specialist_router | delta_contacts | 0.0827 | 133.0956 | 90.78 | 26 | Benchmark_A_Complex_Unseen | [-0.4616, 0.5253] |
| B8_local_field_oligomer | delta_contacts | -0.2628 | 136.9256 | 93.1135 | 26 | Benchmark_A_Complex_Unseen | [-0.6452, 0.2438] |
| B9_full_stage10 | delta_contacts | -0.0127 | 133.7556 | 91.3357 | 26 | Benchmark_A_Complex_Unseen | [-0.5575, 0.4558] |
| B0_zero_change | delta_hbonds | nan | 53.322 | 38.3846 | 26 | Benchmark_A_Complex_Unseen | nan |
| B1_stage9_baseline | delta_hbonds | 0.3815 | 52.9452 | 38.3434 | 26 | Benchmark_A_Complex_Unseen | [-0.0398, 0.7231] |
| B2_robust_linear | delta_hbonds | -0.1651 | 52.3694 | 38.5375 | 26 | Benchmark_A_Complex_Unseen | [-0.6179, 0.3030] |
| B3_huber | delta_hbonds | 0.3815 | 52.9452 | 38.3434 | 26 | Benchmark_A_Complex_Unseen | [-0.0398, 0.7231] |
| B4_local_geo_field | delta_hbonds | 0.2216 | 52.3646 | 38.2157 | 26 | Benchmark_A_Complex_Unseen | [-0.1832, 0.5832] |
| B5_oligomer_aware | delta_hbonds | 0.3815 | 52.9452 | 38.3434 | 26 | Benchmark_A_Complex_Unseen | [-0.0398, 0.7231] |
| B6_normalized_multitask | delta_hbonds | 0.2571 | 51.968 | 38.3221 | 26 | Benchmark_A_Complex_Unseen | [-0.2473, 0.7039] |
| B7_specialist_router | delta_hbonds | 0.1241 | 51.6679 | 37.9981 | 26 | Benchmark_A_Complex_Unseen | [-0.3785, 0.5408] |
| B8_local_field_oligomer | delta_hbonds | 0.2181 | 52.648 | 38.2795 | 26 | Benchmark_A_Complex_Unseen | [-0.1767, 0.5745] |
| B9_full_stage10 | delta_hbonds | 0.0968 | 52.0472 | 38.2121 | 26 | Benchmark_A_Complex_Unseen | [-0.3130, 0.4818] |
| B0_zero_change | dna_groove | nan | 0.2971 | 0.2531 | 26 | Benchmark_A_Complex_Unseen | nan |
| B1_stage9_baseline | dna_groove | -0.0425 | 0.4364 | 0.4079 | 26 | Benchmark_A_Complex_Unseen | [-0.4588, 0.5070] |
| B2_robust_linear | dna_groove | 0.2647 | 0.3973 | 0.3491 | 26 | Benchmark_A_Complex_Unseen | [-0.1201, 0.5898] |
| B3_huber | dna_groove | -0.0425 | 0.4364 | 0.4079 | 26 | Benchmark_A_Complex_Unseen | [-0.4588, 0.5070] |
| B4_local_geo_field | dna_groove | -0.0713 | 0.3503 | 0.2839 | 26 | Benchmark_A_Complex_Unseen | [-0.4832, 0.4720] |
| B5_oligomer_aware | dna_groove | -0.0425 | 0.4364 | 0.4079 | 26 | Benchmark_A_Complex_Unseen | [-0.4588, 0.5070] |
| B6_normalized_multitask | dna_groove | -0.0425 | 0.4364 | 0.4079 | 26 | Benchmark_A_Complex_Unseen | [-0.4588, 0.5070] |
| B7_specialist_router | dna_groove | 0.0261 | 0.3695 | 0.3068 | 26 | Benchmark_A_Complex_Unseen | [-0.4046, 0.4514] |
| B8_local_field_oligomer | dna_groove | -0.0672 | 0.3756 | 0.3361 | 26 | Benchmark_A_Complex_Unseen | [-0.5076, 0.4875] |
| B9_full_stage10 | dna_groove | 0.1646 | 0.3433 | 0.2972 | 26 | Benchmark_A_Complex_Unseen | [-0.2559, 0.5506] |
| B0_zero_change | internal_deform | nan | 3.3181 | 1.4412 | 26 | Benchmark_A_Complex_Unseen | nan |
| B1_stage9_baseline | internal_deform | 0.0065 | 3.4601 | 1.8358 | 26 | Benchmark_A_Complex_Unseen | [-0.3883, 0.4338] |
| B2_robust_linear | internal_deform | 0.0607 | 3.0624 | 1.1913 | 26 | Benchmark_A_Complex_Unseen | [-0.3663, 0.4883] |
| B3_huber | internal_deform | 0.0065 | 3.4601 | 1.8358 | 26 | Benchmark_A_Complex_Unseen | [-0.3883, 0.4338] |
| B4_local_geo_field | internal_deform | 0.0607 | 3.185 | 1.374 | 26 | Benchmark_A_Complex_Unseen | [-0.3588, 0.4601] |
| B5_oligomer_aware | internal_deform | 0.0065 | 3.4601 | 1.8358 | 26 | Benchmark_A_Complex_Unseen | [-0.3883, 0.4338] |
| B6_normalized_multitask | internal_deform | 0.0065 | 3.4601 | 1.8358 | 26 | Benchmark_A_Complex_Unseen | [-0.3883, 0.4338] |
| B7_specialist_router | internal_deform | 0.2356 | 3.9873 | 2.6361 | 26 | Benchmark_A_Complex_Unseen | [-0.1644, 0.5991] |
| B8_local_field_oligomer | internal_deform | 0.0929 | 3.2998 | 1.5928 | 26 | Benchmark_A_Complex_Unseen | [-0.3216, 0.4804] |
| B9_full_stage10 | internal_deform | 0.1738 | 3.5384 | 1.9941 | 26 | Benchmark_A_Complex_Unseen | [-0.2304, 0.5376] |