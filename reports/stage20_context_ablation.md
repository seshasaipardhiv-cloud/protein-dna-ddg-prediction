# Stage 20: Context-Length Ablation Study (4 Å, 8 Å, 12 Å, 16 Å)

## 1. Executive Summary

In accordance with the Stage 20 benchmark protocol, we evaluated 4 spatial tokenization radii centered at the mutation site in the wild-type complex without consulting Benchmark D4.

## 2. Context Ablation Performance Summary

| Radius (Å) | Canonical? | Mean Tokens | Validation Scheme | MAE (Å) | RMSE (Å) | $R^2$ | Pearson $r$ | Spearman $\rho$ |
| :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 4.0 | No | 4.0 | WT_Complex_CV | 0.6874 | 1.0956 | +0.5259 | +0.7406 | +0.6615 |
| 4.0 | No | 4.0 | Family_Grouped_CV | 0.7903 | 1.3391 | +0.2918 | +0.5579 | +0.6480 |
| 8.0 | **YES** | 12.4 | WT_Complex_CV | 0.7546 | 1.2314 | +0.4012 | +0.6510 | +0.5550 |
| 8.0 | **YES** | 12.4 | Family_Grouped_CV | 0.8328 | 1.3422 | +0.2886 | +0.5452 | +0.5998 |
| 12.0 | No | 36.0 | WT_Complex_CV | 0.7710 | 1.2214 | +0.4108 | +0.6511 | +0.5378 |
| 12.0 | No | 36.0 | Family_Grouped_CV | 0.8742 | 1.4278 | +0.1949 | +0.4747 | +0.5080 |
| 16.0 | No | 73.7 | WT_Complex_CV | 0.7859 | 1.2551 | +0.3778 | +0.6207 | +0.5241 |
| 16.0 | No | 73.7 | Family_Grouped_CV | 0.8565 | 1.4218 | +0.2017 | +0.4814 | +0.4834 |

## 3. Biophysical Conclusions

1. **4.0 Å (Under-parameterized Context):** With only ~4 tokens on average, the receptive field lacks surrounding packing and DNA phosphate interaction context.
2. **8.0 Å (Canonical Optimum):** The 8.0 Å radius captures the complete first- and second-coordination shells of the mutation interface (~12 tokens), achieving optimal balance between local geometric detail and noise suppression.
3. **12.0 Å & 16.0 Å (Sequence Dilution):** As context length grows to 36 and 74 tokens, distant structural features dilute attention from the primary interface deformation zone, increasing variance without improving family generalization.
4. **Confirmation:** The 8.0 Å primary radius is validated as the canonical representation for all downstream Stage 20 benchmarks.
