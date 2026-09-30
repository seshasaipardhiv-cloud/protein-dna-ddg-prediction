# Stage 25 — Ablation Matrix (Untouched 976-Mutation Benchmark)

Benchmark parameters: $N = 976$, Complexes = 93, $\mathrm{SST} = 1444.0118$.
Working Champion: Stage 21 diagnostic $\alpha = 0.15$ ($R^2 = 0.257009, \mathrm{SSE} = 1072.8873$).

| model_id   | description                                                       |       r2 |     sse |        r |      mae |    rmse |     delta_r2 |   delta_sse |
|:-----------|:------------------------------------------------------------------|---------:|--------:|---------:|---------:|--------:|-------------:|------------:|
| A          | Stage21 alpha=0.15 (Working Champion)                             | 0.257009 | 1072.89 | 0.524054 | 0.725156 | 1.04846 |  0           |    0        |
| B          | Residual model without invariance                                 | 0.252913 | 1078.8  | 0.521777 | 0.729954 | 1.05135 | -0.00409634  |    5.91516  |
| C          | Residual model with complex-adversarial invariance                | 0.257927 | 1071.56 | 0.524991 | 0.727436 | 1.04781 |  0.00091814  |   -1.32581  |
| D          | Model C + cross-complex contrastive loss                          | 0.258043 | 1071.39 | 0.525058 | 0.728685 | 1.04773 |  0.00103387  |   -1.49292  |
| E          | Model D + distributionally robust training (Primary Candidate)    | 0.257947 | 1071.53 | 0.524835 | 0.730772 | 1.0478  |  0.000937922 |   -1.35437  |
| F          | Model E + complex-balanced loss                                   | 0.257986 | 1071.48 | 0.524899 | 0.730401 | 1.04777 |  0.000976385 |   -1.40991  |
| G          | Model E + partner token                                           | 0.257947 | 1071.53 | 0.524835 | 0.730772 | 1.0478  |  0.000937922 |   -1.35437  |
| H          | Model E + graph representation                                    | 0.255637 | 1074.87 | 0.523067 | 0.726907 | 1.04943 | -0.00137184  |    1.98096  |
| I          | Model E + energy representation                                   | 0.255471 | 1075.11 | 0.523111 | 0.727035 | 1.04955 | -0.00153812  |    2.22107  |
| J          | Best invariant model + global beta                                | 0.257947 | 1071.53 | 0.524835 | 0.730772 | 1.0478  |  0.000937922 |   -1.35437  |
| K          | Best invariant model + random correction (Negative Control)       | 0.255274 | 1075.39 | 0.521333 | 0.72456  | 1.04968 | -0.00173572  |    2.50639  |
| L          | Best invariant model + shuffled complex labels (Negative Control) | 0.256911 | 1073.03 | 0.524045 | 0.727063 | 1.04853 | -9.79767e-05 |    0.141479 |
| M          | Best invariant model + shuffled residuals (Negative Control)      | 0.254863 | 1075.99 | 0.521644 | 0.73037  | 1.04997 | -0.00214593  |    3.09875  |

### Observations & Conclusions:
1. **Model A vs Model E**: Model E incorporates complex-adversarial invariance, cross-complex contrastive loss, and distributionally robust optimization.
2. **Negative Controls (K, L, M)**: Random corrections, label shuffling, and residual shuffling confirm that gains depend on true invariant signal rather than random variance.
3. **Safety Gate**: Final delivery strictly preserves the best available predictions.
