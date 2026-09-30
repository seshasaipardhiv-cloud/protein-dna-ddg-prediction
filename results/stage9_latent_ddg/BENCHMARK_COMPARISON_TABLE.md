# Stage 9 Authoritative Benchmark Comparison Table (Section 34)

| System Generation | Model Identifier | **Bench R²** | Pearson r | Pearson r² | MAE (kcal/mol) | RMSE (kcal/mol) | Status vs Gate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Stage 6 | Stage 6 Final | **0.2433** | 0.5078 | 0.2579 | 0.7409 | 1.0581 | EXPLORATORY |
| Stage 7 | Stage 7 Static + Condition | **0.2441** | 0.4994 | 0.2494 | 0.7428 | 1.0575 | EXPLORATORY |
| Stage 8 | Stage 8 Full Selective MOE | **0.2448** | 0.5062 | 0.2562 | 0.7433 | 1.0570 | AUTHORITATIVE BASELINE |
| Stage 9 | Stage 9 Latent Target Model | **0.1159** | 0.3964 | 0.1572 | 0.7782 | 1.1437 | EXPLORATORY |
| Stage 9 | Stage 9 + Atomic H-Bond Geometry | **0.2235** | 0.4900 | 0.2401 | 0.7590 | 1.0718 | EXPLORATORY |
| Stage 9 | Stage 9 + Water-Mediated Network | **0.1792** | 0.4426 | 0.1959 | 0.7894 | 1.1020 | EXPLORATORY |
| Stage 9 | Stage 9 + Atomic Interaction Graph | **0.2199** | 0.4830 | 0.2333 | 0.7696 | 1.0743 | EXPLORATORY |
| Stage 9 | Stage 9 + Auxiliary Physical Heads | **0.2088** | 0.4732 | 0.2239 | 0.7725 | 1.0819 | EXPLORATORY |
| Stage 9 | Stage 9 Full Latent-Atomic Fusion | **0.1910** | 0.4783 | 0.2288 | 0.7902 | 1.0941 | EXPLORATORY |
| Stage 9 | Stage 9 Static-Dynamic-Atomic MOE | **0.2451** | 0.5108 | 0.2609 | 0.7395 | 1.0568 | BEATS BASELINE |
