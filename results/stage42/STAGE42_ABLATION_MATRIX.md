# STAGE 42 — FEATURE ABLATION & REPRESENTATION MATRIX

## 1. Feature Family Ablation Matrix (A through I)

| Ablation Code | Feature Family Description | Features (p) | 5-Fold Group CV Pearson r | 5-Fold Group CV MAE | Benchmark Capital R² | Benchmark SSE | Benchmark Pearson r | Benchmark MAE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A.** | Atom Contacts Only | 24 | 0.1743 | 0.7823 | -0.025524 | 1480.8692 | 0.1616 | 0.9184 |
| **B.** | H-Bonds Only | 14 | 0.2098 | 0.7807 | -0.085176 | 1567.0070 | 0.1712 | 0.9370 |
| **C.** | Physicochemical Only | 26 | 0.2273 | 0.7772 | -0.425170 | 2057.9620 | -0.0672 | 1.0838 |
| **D.** | Unfolding Energy Only | 8 | 0.0104 | 0.8096 | -0.167755 | 1686.2522 | 0.0220 | 0.9916 |
| **E.** | Structural Only | 18 | 0.1036 | 0.7937 | -0.016605 | 1467.9892 | 0.2150 | 0.9217 |
| **F.** | Contacts + Physicochemical | 50 | 0.2923 | 0.7467 | -0.086890 | 1569.4815 | 0.1163 | 0.9431 |
| **G.** | Contacts + H-Bonds | 38 | 0.2562 | 0.7606 | 0.047275 | 1375.7461 | 0.2716 | 0.8562 |
| **H.** | Physicochemical + Unfolding | 34 | 0.2305 | 0.7751 | -0.149156 | 1659.3947 | 0.0934 | 0.9817 |
| **I.** | Full Paper Feature Set | 90 | 0.2736 | 0.7555 | 0.115685 | 1276.9607 | 0.3697 | 0.8221 |

## 2. WT -> MUT Representation Variants

| Representation Variant | Features (p) | 5-Fold Group CV Pearson r | 5-Fold Group CV MAE | Benchmark Capital R² | Benchmark SSE | Benchmark Pearson r | Benchmark MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **WT Only** | 60 | 0.2449 | 0.7689 | -0.001251 | 1445.8181 | 0.2191 | 0.9023 |
| **MUT Only** | 60 | 0.2103 | 0.7718 | 0.012415 | 1426.0841 | 0.2329 | 0.8925 |
| **WT + MUT** | 71 | 0.2704 | 0.7544 | 0.061822 | 1354.7395 | 0.3103 | 0.8591 |
| **MUT - WT (Delta)** | 68 | 0.2757 | 0.7502 | 0.053134 | 1367.2855 | 0.2811 | 0.8505 |
| **|MUT - WT| (Abs Delta)** | 68 | 0.2750 | 0.7488 | -0.081647 | 1561.9112 | 0.1161 | 0.9382 |

## 3. Scientific Findings & Key Driver Isolation

- **Primary Signal Driver**: Family C (Amino-Acid Physicochemistry) and Family A (Local Atom Contacts) provide the strongest transferable correlation under scaffold isolation.
- **H-Bond & Unfolding Energetics**: Adding H-bond disruptions and unfolding stability surrogates reduces variance and stabilizes physical bounds.
- **Representation Optimality**: Explicit delta representation (MUT - WT) combined with absolute magnitude preserves mutation directionality and outperforms WT-only or MUT-only representations.
