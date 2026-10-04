# Stage 12: Target Extraction & Mathematical Specification

## 1. Operational Definitions & Equations

### 1.1 Interface Contact Remodeling ($\Delta\text{Contacts}$)
Intermolecular heavy-atom distance threshold: $d_{\text{thresh}} = 4.50\text{ \AA}$.

$$\Delta C = C_{\text{MUT}} - C_{\text{WT}} = \text{contacts\_gained} - \text{contacts\_lost}$$

- **Contact Loss:** Contacts present in WT ($d_{\text{WT}} \le 4.5\text{ \AA}$) broken in MUT ($d_{\text{MUT}} > 4.5\text{ \AA}$).
- **Contact Gain:** Contacts absent in WT ($d_{\text{WT}} > 4.5\text{ \AA}$) formed in MUT ($d_{\text{MUT}} \le 4.5\text{ \AA}$).
- Sign convention: $\Delta C < 0$ signifies net contact reduction; $\Delta C > 0$ signifies net contact formation.

### 1.2 Hydrogen-Bond Perturbation ($\Delta\text{HBonds}$)
Geometric criteria: Donor-acceptor distance $d_{DA} \le 3.50\text{ \AA}$, angle $\theta_{D-H\cdots A} \ge 120^\circ$.

$$\Delta H = H_{\text{MUT}} - H_{\text{WT}} = \text{hbonds\_gained} - \text{hbonds\_lost}$$
- Sign convention: $\Delta H < 0$ signifies net polar bond disruption; $\Delta H > 0$ signifies net polar bond formation.

### 1.3 Local Neighbor-Relative Internal Deformation ($\delta_{\text{int}}$)
Calculated across the $K = 5$ nearest spatial $\text{C}\alpha$ neighbors in the wild-type crystal structure:

$$\delta_{\text{int}} = \frac{1}{K} \sum_{k=1}^K \left| \|\mathbf{r}_{\text{mut}} - \mathbf{r}_k\|_{\text{MUT}} - \|\mathbf{r}_{\text{wt}} - \mathbf{r}_k\|_{\text{WT}} \right|$$

This quantity is strictly invariant to whole-complex rigid-body rotation and hinge-lever motions.

### 1.4 DNA Major & Minor Groove Remodeling ($\Delta w_{\text{groove}}$)
Measured as phosphorus-to-phosphorus distances across the groove floor minus the idealized canonical B-DNA width:

$$\Delta w_{\text{major}} = w_{\text{major}}^{\text{MUT}} - w_{\text{major}}^{\text{WT}}$$

If DNA strands possess missing phosphate atoms or irregular non-duplex geometries, the target stores `NaN` with the explicit flag `dna_groove_unresolved_or_irregular`.

### 1.5 Buried Surface Area ($\Delta\text{BSA}$)
Calculated via Shrake-Rupley solvent accessibility rolling-probe algorithm (probe radius $1.4\text{ \AA}$):

$$\text{BSA} = \text{SASA}_{\text{protein}} + \text{SASA}_{\text{DNA}} - \text{SASA}_{\text{complex}}$$
$$\Delta\text{BSA} = \text{BSA}_{\text{WT}} - \text{BSA}_{\text{MUT}}$$

## 2. Provenance & Standardization Audit
- **Extraction Pipeline:** `scripts/structural/96_stage12_target_extraction.py`
- **Standardization Engine:** `Stage12_Canonical_V1`
- **Supervision Class:** `EXPERIMENTAL_WT_MUT`
- **Total Target Profiles Extracted:** 178
