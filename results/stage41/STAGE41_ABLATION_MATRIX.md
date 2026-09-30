# STAGE 41: COMPONENT DECOMPOSITION & ABLATION MATRIX
## Historical ~0.279 Signal Attribution Across Subcomponents

| Code | Component / Subsystem | Capital R² | SSE (kcal/mol)² | Pearson r | MAE | Delta SSE vs S36 | Delta R² vs S36 | Description |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **A** | Base Stage 36 Champion | 0.269270 | 1055.1831 | 0.5317 | 0.7250 | +0.0000 | -0.000000 | Official frozen baseline (alpha_A=0.02, alpha_B=0.01) |
| **B** | Full Historical Correction | 0.278048 | 1042.5077 | 0.5420 | 0.7345 | -12.6754 | +0.008778 | Unconstrained Stage 37 fusion (alpha_A=0.9270, alpha_B=0.0989) |
| **C** | Geometry Component (Spatial Shells) | 0.272861 | 1049.9968 | 0.5337 | 0.7231 | -5.1863 | +0.003591 | Spatial distance shells contribution isolated from Channel A |
| **D** | Physicochemical Component | 0.275732 | 1045.8514 | 0.5353 | 0.7216 | -9.3317 | +0.006462 | Amino acid physicochemical delta contribution isolated from Channel A |
| **E** | H-Bond Disruption Channel | 0.269798 | 1054.4198 | 0.5320 | 0.7248 | -0.7633 | +0.000528 | Explicit hydrogen bond disruption channel (Channel B alone) |
| **F** | Dynamics Component | 0.269270 | 1055.1831 | 0.5317 | 0.7250 | +0.0000 | -0.000000 | Interface flexibility/dynamics feature ablation (zero independent signal) |
| **G** | Retrieval Component | 0.271379 | 1052.1380 | 0.5327 | 0.7238 | -3.0451 | +0.002109 | Homology/analogue retrieval ablation |
| **H** | Sign Component (Direction Only) | 0.276199 | 1045.1772 | 0.5347 | 0.7212 | -10.0059 | +0.006929 | Sign of Channel A with constant mean amplitude |
| **I** | Amplitude Component (Magnitude Only) | 0.269280 | 1055.1684 | 0.5317 | 0.7249 | -0.0147 | +0.000010 | Magnitude of Channel A with mean sign |
| **J** | Domain & Reliability Component | 0.269818 | 1054.3916 | 0.5321 | 0.7249 | -0.7915 | +0.000548 | Complex domain support and soft reliability gating (Stage 40) |
