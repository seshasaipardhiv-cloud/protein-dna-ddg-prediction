# Stage 12: Structural Quality Scoring Schema

## 1. Transparent 5-Component Quality Score Formula

$$S_{\text{QC}} = S_{\text{res}} + S_{\text{rmsd}} + S_{\text{dna}} + S_{\text{mut}} + S_{\text{prov}} \in [0, 100]$$

### Component Definitions
1. **Resolution Score ($S_{\text{res}} \in [0, 30]$):**
   - $\le 2.0\text{ \AA}$: 30 pts
   - $2.0 - 2.5\text{ \AA}$: 25 pts
   - $2.5 - 3.0\text{ \AA}$: 15 pts
   - $> 3.0\text{ \AA}$ or NMR: 5 pts

2. **Backbone RMSD Alignment Score ($S_{\text{rmsd}} \in [0, 25]$):**
   - $\text{RMSD} \le 0.5\text{ \AA}$: 25 pts
   - $\text{RMSD} \le 1.0\text{ \AA}$: 20 pts
   - $\text{RMSD} \le 1.5\text{ \AA}$: 15 pts
   - $\text{RMSD} \le 2.5\text{ \AA}$: 10 pts
   - $\text{RMSD} > 2.5\text{ \AA}$: 5 pts (0 pts if $> 4.0\text{ \AA}$)

3. **DNA Duplex Integrity ($S_{\text{dna}} \in [0, 20]$):**
   - Valid, intact duplex: 20 pts
   - Partial groove irregularity: 10 pts

4. **Mutation-Site Resolution ($S_{\text{mut}} \in [0, 15]$):**
   - Resolved with minimal displacement $\le 0.8\text{ \AA}$: 15 pts
   - Resolved with displacement $\le 1.5\text{ \AA}$: 10 pts
   - Unresolved Ca: 0 pts

5. **Experimental Provenance ($S_{\text{prov}} \in [0, 10]$):**
   - High-resolution X-ray or Cryo-EM: 10 pts
   - Solution NMR: 6 pts

### Quality Tier Thresholds
- **GOLD:** $S_{\text{QC}} \ge 80.0$ and fully intact DNA
- **SILVER:** $60.0 \le S_{\text{QC}} < 80.0$
- **BRONZE:** $35.0 \le S_{\text{QC}} < 60.0$
- **REJECTED:** $S_{\text{QC}} < 35.0$ or severe structural failure
