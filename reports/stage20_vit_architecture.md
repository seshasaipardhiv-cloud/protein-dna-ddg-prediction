# Stage 20: Structure-Aware Vision Transformer Architecture Specification

## 1. Architectural Design & Parameter Budget

Rather than destructively rasterizing 3D protein–DNA structures into naive 2D pixels, the Stage 20 Vision Transformer operates directly on a **physically meaningful sequence of structural tokens** centered around the mutation site in the wild-type complex.

### Parameter Budget Audit (N=303 Development Observations)

| Architecture | Embed Dim | Heads | Blocks | MLP Ratio | Dropout | Trainable Params | Observations | Params / Obs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ViT-Small-A** | 128 | 4 | 4 | 2 | 0.1 | 594,564 | 303 | 1962.3 |
| **ViT-Small-B** | 192 | 6 | 6 | 2 | 0.1 | 1,909,828 | 303 | 6303.1 |
| **ViT-Small-C** | 256 | 8 | 6 | 2 | 0.1 | 3,373,828 | 303 | 11134.7 |

> **Scientific Observation on Parameter Scaling:**
> In structural bioinformatics with $N=303$ experimental observations, even `ViT-Small-A` possesses ~595k parameters > (~1,962 params/sample). Consequently, heavy regularization (dropout=0.1, weight decay=1e-4, early stopping) > is essential to prevent parameter over-allocation.

## 2. Multi-Task Readout Head Configurations

| Configuration | Head 1: 8A Deform | Head 2: Ca Displ | Head 3: Contact Loss | Head 4: Contact Gain | Scientific Focus |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **V0** | Yes (MSE) | No | No | No | Primary continuous geometric deformation alone |
| **V1** | Yes (MSE) | Yes (MSE) | No | No | Multi-target continuous geometric displacement |
| **V2** | Yes (MSE) | No | Yes (BCE) | Yes (BCE) | Hybrid continuous deformation + discrete contact remodeling |
| **V3** | Yes (MSE) | Yes (MSE) | Yes (BCE) | Yes (BCE) | Full multitask structural representation |

## 3. Structure-Aware Positional Encodings

1. **P0 (Learned 1D Position):** Standard learned sequence positional embedding $E_{\text{pos}}(i)$.
2. **P1 (Position + 3D Radial Distance):** $E_{\text{pos}}(i) + \text{MLP}_{\text{dist}}(r_i)$, where $r_i$ is the exact 3D Euclidean distance from token $i$ to mutation $\text{C}\alpha$.
3. **P2 (Position + Radial Distance + Interface Role):** $E_{\text{pos}}(i) + \text{MLP}_{\text{dist}}(r_i) + E_{\text{role}}(\text{role}_i)$, explicitly encoding biological functional identity (`[CLS]`, `[MUT]`, `Prot_Core`, `Prot_Interface`, `DNA_Core`, `DNA_Interface`).
