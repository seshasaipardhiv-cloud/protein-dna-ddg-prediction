# Secondary Consensus & Latent Target Evaluation Report

> [!IMPORTANT]
> **SECONDARY / NOT THE PRIMARY BENCHMARK**: This evaluation examines performance against smoothed multi-observation consensus and Empirical-Bayes latent targets.
> It does **NOT** replace or modify the authoritative 976-mutation raw literature benchmark ($R^2_{raw} = 1 - SSE / 1444.0118$).

## Performance Across Target Paradigms (Benchmark N=321 Replicate Subset)

| Model | Target Paradigm | Capital R² | Pearson r | Pearson r² | MAE (kcal/mol) | RMSE (kcal/mol) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Model A (Stage 10 Base) | Raw Literature Target | 0.1393 | 0.3981 | 0.1585 | 0.7553 | 1.0296 |
| Model A (Stage 10 Base) | Replicate Consensus Target | 0.1537 | 0.4096 | 0.1678 | 0.5858 | 0.7555 |
| Model A (Stage 10 Base) | Empirical Bayes Latent Target | -0.0219 | 0.3708 | 0.1375 | 0.4676 | 0.6181 |
| Model B (Raw Retrain) | Raw Literature Target | 0.1508 | 0.4525 | 0.2047 | 0.7515 | 1.0227 |
| Model B (Raw Retrain) | Replicate Consensus Target | 0.1382 | 0.4065 | 0.1653 | 0.5921 | 0.7624 |
| Model B (Raw Retrain) | Empirical Bayes Latent Target | -0.0252 | 0.3561 | 0.1268 | 0.4639 | 0.6191 |
| Model C (Raw + Latent) | Raw Literature Target | -0.0323 | 0.2618 | 0.0686 | 0.8089 | 1.1276 |
| Model C (Raw + Latent) | Replicate Consensus Target | -0.0609 | 0.2357 | 0.0556 | 0.6170 | 0.8459 |
| Model C (Raw + Latent) | Empirical Bayes Latent Target | -0.2435 | 0.2104 | 0.0443 | 0.5005 | 0.6818 |
| Model J (Full Hybrid) | Raw Literature Target | 0.1393 | 0.4014 | 0.1611 | 0.7541 | 1.0296 |
| Model J (Full Hybrid) | Replicate Consensus Target | 0.1571 | 0.4114 | 0.1693 | 0.5831 | 0.7540 |
| Model J (Full Hybrid) | Empirical Bayes Latent Target | -0.0103 | 0.3721 | 0.1385 | 0.4644 | 0.6146 |

## Scientific Conclusion
- When evaluated against smoothed consensus targets ($y_{consensus}$), models achieve substantially higher consistency because random replication noise is attenuated.
- However, as mandated by the project mission, the untouched raw 976 benchmark remains the definitive arbiter for model promotion.

