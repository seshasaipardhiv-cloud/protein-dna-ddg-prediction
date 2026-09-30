# Stage 10 Required Ablation Matrix

| Model | OOF R² | **Benchmark R²** | Pearson r | Pearson r² | MAE | RMSE | **ΔR² vs Stage 9** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Model A: Stage 9 Base | 0.0143 | **0.2451** | 0.5108 | 0.2609 | 0.7395 | 1.0568 | **+0.0000** |
| Model B: Base + raw residual | 0.0196 | **0.2439** | 0.5102 | 0.2603 | 0.7408 | 1.0577 | **-0.0012** |
| Model C: Base + gated residual | 0.0154 | **0.2450** | 0.5108 | 0.2609 | 0.7397 | 1.0569 | **-0.0001** |
| Model D: Base + OOD gate | 0.0165 | **0.2448** | 0.5109 | 0.2611 | 0.7399 | 1.0570 | **-0.0003** |
| Model E: Base + dir/mag residual | 0.0126 | **0.2454** | 0.5113 | 0.2614 | 0.7388 | 1.0566 | **+0.0003** |
| Model F: Base + condition residual | 0.0144 | **0.2451** | 0.5108 | 0.2609 | 0.7395 | 1.0568 | **+0.0000** |
| Model G: Base + source residual | 0.0143 | **0.2451** | 0.5108 | 0.2609 | 0.7395 | 1.0568 | **+0.0000** |
| Model H: Base + specialist ensemble | 0.0148 | **0.2451** | 0.5111 | 0.2612 | 0.7394 | 1.0568 | **-0.0000** |
| Model I: Full Stage 10 System | 0.0122 | **0.2454** | 0.5113 | 0.2614 | 0.7386 | 1.0566 | **+0.0003** |
