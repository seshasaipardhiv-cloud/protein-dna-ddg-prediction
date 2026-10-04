# Stage 14: Target Sign Convention Audit & Mathematical Definitions

## 1. Executive Summary & Strict Sign Policy
Across Stage 14, **ALL physical perturbation metrics follow the exact canonical convention:**

$$\Delta X = X_{\text{MUT}} - X_{\text{WT}}$$

A positive value indicates an **increase in the mutant structure**, while a negative value indicates a **reduction/loss** relative to wild-type.

## 2. Mathematical Target Definitions

### 2.1 Interface Contact Remodeling ($\Delta C$)
$$\Delta C = C_{\text{MUT}} - C_{\text{WT}} = \text{contacts\_gained} - \text{contacts\_lost}$$
- Threshold: $d_{\text{heavy-atom}} \le 4.50\text{ \AA}$ between protein and DNA.
- **Contacts Lost:** Intermolecular pairs present in WT ($d_{\text{WT}} \le 4.5\text{ \AA}$) but broken in MUT ($d_{\text{MUT}} > 4.5\text{ \AA}$).
- **Contacts Gained:** Intermolecular pairs absent in WT ($d_{\text{WT}} > 4.5\text{ \AA}$) but formed in MUT ($d_{\text{MUT}} \le 4.5\text{ \AA}$).

### 2.2 Hydrogen Bond Remodeling ($\Delta H$)
$$\Delta H = H_{\text{MUT}} - H_{\text{WT}} = \text{hbonds\_gained} - \text{hbonds\_lost}$$
- Threshold: Polar donor-acceptor distance $d_{DA} \le 3.50\text{ \AA}$ between protein and DNA.

### 2.3 Internal Neighbor-Relative Deformation ($\delta_{\text{int}}$)
$$\delta_{\text{int}} = \frac{1}{K} \sum_{k=1}^K \left| \|\mathbf{r}_{\text{mut}} - \mathbf{r}_k\|_{\text{MUT}} - \|\mathbf{r}_{\text{wt}} - \mathbf{r}_k\|_{\text{WT}} \right|$$
- Evaluated across $K = 5$ nearest spatial $\text{C}\alpha$ neighbors in the wild-type crystal structure.
- Invariant to whole-complex rigid-body rotation and domain hinge motion.

### 2.4 DNA Groove Perturbations
$$\Delta w_{\text{major}} = w_{\text{major}}^{\text{MUT}} - w_{\text{major}}^{\text{WT}}$$
$$\Delta w_{\text{minor}} = w_{\text{minor}}^{\text{MUT}} - w_{\text{minor}}^{\text{WT}}$$

## 3. Empirical Verification of Sign Consistency
- Total valid pairs audited: **298**
- Total pairs compliant with $\Delta C = \text{gained} - \text{lost}$: **298** (100% compliance)
- Explicit metadata conversion fields: `delta_contacts_definition = 'MUT_minus_WT'` recorded on every row.
