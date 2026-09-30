# Stage 18 Primary Ablation Matrix (19 Configurations)

Evaluated on the frozen 976-mutation zero-shot benchmark ($N=976, \mathrm{SST}=1444.0118$):

| Code | Configuration | Strategy / Components | Capital $R^2$ | Pearson $r$ | Pearson $r^2$ | MAE | RMSE | SSE | $\Delta R^2$ | $\Delta\mathrm{SSE}$ |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A** | Champion only | Frozen Stage 14/15 reference | **0.2497** | 0.5236 | 0.2741 | 0.7366 | 1.0536 | 1083.5002 | -0.0000 | -0.0001 |
| **B** | WT->MUT geometry only | Linear/Ridge on transformation features | **0.1685** | 0.4199 | 0.1763 | 0.8086 | 1.1092 | 1200.7379 | -0.0812 | +117.2376 |
| **C** | Mechanism specialists only | Uniform average of 8 specialists | **0.1085** | 0.4745 | 0.2252 | 0.8092 | 1.1485 | 1287.3053 | -0.1412 | +203.8050 |
| **D** | Mechanism mixture only | Simplex-gated mechanism mixture | **0.1122** | 0.4716 | 0.2224 | 0.8068 | 1.1461 | 1281.9700 | -0.1375 | +198.4697 |
| **E** | Analog retrieval only | Contextual retrieval model | **-0.2007** | 0.2343 | 0.0549 | 0.9947 | 1.3328 | 1733.8192 | -0.4504 | +650.3189 |
| **F** | WT->MUT + analog | 0.5 WT->MUT + 0.5 Analog | **0.0850** | 0.3608 | 0.1302 | 0.8497 | 1.1635 | 1321.2861 | -0.1647 | +237.7858 |
| **G** | WT->MUT + mechanism | 0.5 WT->MUT + 0.5 Mechanism | **0.1657** | 0.4441 | 0.1972 | 0.7877 | 1.1110 | 1204.6671 | -0.0840 | +121.1668 |
| **H** | Mechanism + analog | 0.5 Mechanism + 0.5 Analog | **0.0566** | 0.2978 | 0.0887 | 0.8586 | 1.1814 | 1362.2413 | -0.1931 | +278.7410 |
| **I** | WT->MUT + mechanism + analog | 1/3 WT + 1/3 Mech + 1/3 Analog | **0.1277** | 0.3854 | 0.1485 | 0.8172 | 1.1360 | 1259.5835 | -0.1220 | +176.0832 |
| **J** | Pairwise/contrastive only | Multitask pairwise encoder | **-1.1939** | 0.2174 | 0.0472 | 1.3254 | 1.8016 | 3168.0142 | -1.4436 | +2084.5139 |
| **K** | Pairwise + mechanism | 0.5 Pairwise + 0.5 Mechanism | **-0.1427** | 0.2555 | 0.0653 | 0.9641 | 1.3003 | 1650.1067 | -0.3924 | +566.6064 |
| **L** | Pairwise + analog | 0.5 Pairwise + 0.5 Analog | **-0.4508** | 0.2419 | 0.0585 | 1.1044 | 1.4651 | 2095.0410 | -0.7005 | +1011.5407 |
| **M** | Full Stage18 (gated raw) | Champion + learned α (before circuit breaker) | **0.2210** | 0.4795 | 0.2300 | 0.7705 | 1.0736 | 1124.9534 | -0.0287 | +41.4531 |
| **N** | Full Stage18 w/o retrieval | 0.5 Mechanism + 0.5 Pairwise | **-0.1427** | 0.2555 | 0.0653 | 0.9641 | 1.3003 | 1650.1067 | -0.3924 | +566.6064 |
| **O** | Full Stage18 w/o mechanism | 0.5 Analog + 0.5 Pairwise | **-0.4508** | 0.2419 | 0.0585 | 1.1044 | 1.4651 | 2095.0410 | -0.7005 | +1011.5407 |
| **P** | Full Stage18 w/o pairwise | 0.5 Mechanism + 0.5 Analog | **0.0566** | 0.2978 | 0.0887 | 0.8586 | 1.1814 | 1362.2413 | -0.1931 | +278.7410 |
| **Q** | Full Stage18 w/o WT->MUT | 0.4 Mech + 0.3 Analog + 0.3 Pairwise | **-0.0453** | 0.2756 | 0.0759 | 0.9182 | 1.2436 | 1509.3643 | -0.2950 | +425.8640 |
| **R** | Full Stage18 unconstrained | Standalone new architecture (alpha=1.0) | **0.2210** | 0.4795 | 0.2300 | 0.7705 | 1.0736 | 1124.9534 | -0.0287 | +41.4531 |
| **S** | Full Stage18 + safety gate | Final delivery (gated non-regression) | **0.2497** | 0.5236 | 0.2741 | 0.7366 | 1.0536 | 1083.5002 | -0.0000 | -0.0001 |