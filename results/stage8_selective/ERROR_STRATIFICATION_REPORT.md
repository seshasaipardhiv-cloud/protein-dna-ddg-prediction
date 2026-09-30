# Stage 8 Error Stratification & Physical Ablation Report

### 1. Physical Component Ablation Waterfall (Section 35)

| Component | **Zero-shot R²** | Step ΔR² | ΔR² vs Stage 7 (0.2441) |
| :--- | :---: | :---: | :---: |
| 1. Static Only | **0.2249** | +0.0000 | -0.0192 |
| 2. Static + Condition | **0.2441** | +0.0192 | +0.0000 |
| 3. Static + Dynamic (Uniform) | **0.1824** | -0.0617 | -0.0617 |
| 4. Static + Dynamic (Selective Routing) | **0.2212** | +0.0388 | -0.0229 |
| 5. + Explicit Hydration | **0.2142** | -0.0070 | -0.0299 |
| 6. + Multi-Scale Electrostatics | **0.2189** | +0.0047 | -0.0252 |
| 7. + DNA Helical Groove Breathing | **0.2110** | -0.0079 | -0.0331 |
| 8. Full Selective MOE | **0.2448** | +0.0338 | +0.0007 |

### 2. Comprehensive Sub-Domain Stratification (Section 34)

| Category | Stratum | N | **Zero-shot R²** | Pearson r | MAE | RMSE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Magnitude | |ΔΔG| < 0.25 kcal/mol | 226 | **-11.6160** | 0.2073 | 0.3928 | 0.4825 |
| Magnitude | 0.25 <= |ΔΔG| < 0.5 kcal/mol | 204 | **-1.0176** | 0.3792 | 0.3940 | 0.5048 |
| Magnitude | 0.5 <= |ΔΔG| < 1.0 kcal/mol | 256 | **0.1187** | 0.5116 | 0.5661 | 0.7072 |
| Magnitude | 1.0 <= |ΔΔG| < 2.0 kcal/mol | 210 | **0.3312** | 0.6725 | 1.0587 | 1.1897 |
| Magnitude | |ΔΔG| >= 2.0 kcal/mol | 80 | **-0.9696** | 0.2369 | 2.3636 | 2.6472 |
| Routing | Flexible Complex (Dynamic Routed) | 633 | **0.2390** | 0.5005 | 0.6922 | 0.9858 |
| Routing | Rigid Complex (Static Routed) | 343 | **0.2407** | 0.5067 | 0.8377 | 1.1772 |
| Hydration | High Hydration Interface | 523 | **0.2249** | 0.4852 | 0.7895 | 1.1142 |
| Hydration | Low Hydration Interface | 453 | **0.2720** | 0.5345 | 0.6901 | 0.9869 |
| Biophysical | Charge Reversal | 22 | **0.0933** | 0.5162 | 0.8608 | 1.1090 |
| Biophysical | Non-Charge Reversal | 954 | **0.2474** | 0.5082 | 0.7406 | 1.0558 |
| Topology | Interface Residue | 679 | **0.2411** | 0.5104 | 0.7891 | 1.1339 |
| Topology | Non-Interface Residue | 297 | **0.2344** | 0.4874 | 0.6387 | 0.8558 |
| Epistemic | High Uncertainty | 488 | **0.2268** | 0.4964 | 0.7126 | 0.9879 |
| Epistemic | Low Uncertainty | 488 | **0.1702** | 0.4425 | 0.7741 | 1.1219 |
