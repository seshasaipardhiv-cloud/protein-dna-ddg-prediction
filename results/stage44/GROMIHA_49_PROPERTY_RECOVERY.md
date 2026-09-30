# GROMIHA 49-PROPERTY NORMALIZED VALUES RECOVERY REPORT

## 1. Asset Metadata
- **File Name:** `49_properties_normalizedValues.csv`
- **Recovered File Path:** `data/stage44_official/49_properties_normalizedValues.csv`
- **Source URL:** `https://web.iitm.ac.in/bioinfo2/cgi-bin/pdamutpred/49_properties_normalizedValues.csv`
- **Original Reference:** M. Michael Gromiha (2005) *J. Chem. Inf. Model.* 45, 494–501. Hosted at IIT Madras Bioinformatics: `https://www.iitm.ac.in/bioinfo/fold_rate/prop_norm.html`
- **Retrieval Date:** 2026-09-29
- **File Size:** 13510 bytes
- **SHA-256 Checksum:** `d740cb040f1e36bad54a8d2ff2329fa08087eb7316e269347b26242aa6b89aea`
- **Row Count:** 130 rows (Rows 0–48: original Gromiha 49 properties; Rows 49–129: additional normalized AAindex properties)
- **Column Count:** 21 columns (`Property, Ala, Asp, Cys, Glu, Phe, Gly, His, Ile, Lys, Leu, Met, Asn, Pro, Gln, Arg, Ser, Thr, Val, Trp, Tyr`)

---

## 2. Official Feature Mapping Used by PDA-MutPred Code
In `pdpredict_new_github.py` (lines 738–760), the script accesses this exact table via:
```python
df2 = pd.read_csv(r"../49_properties_normalizedValues.csv")
d = {'CYS': 'C', 'ASP': 'D', 'SER': 'S', 'GLN': 'Q', 'LYS': 'K', ...}
data = {}
for j in range(len(df2["Property"])):
    for k in df2.columns[1:]:
        if not j in data:
            data[j] = {}
        data[j][d[k.upper()]] = df2.iloc[j][k]

res = mut1[0]     # wild-type amino acid
res2 = mut1[-1]   # mutant amino acid

w1 = data[37][res]
w2 = data[41][res2]
m1 = data[37][res2]
diff = w1 - m1

# DS Feature Vector (lines 1098 & 1138):
# '37.2': round(diff, 2)
# '41': w2
```

### Exact Definition of Official Property 37
- **Row Index:** `37`
- **Property Name:** `-TdSh`
- **Physical Meaning:** Conformational entropy change of hydration during protein folding / interaction (normalized 0 to 1).
- **Exact Values across 20 Amino Acids:**
{'Property': '-TdSh', 'Ala': 0.19, 'Asp': 0.16, 'Cys': 0.21, 'Glu': 0.24, 'Phe': 0.74, 'Gly': 0.0, 'His': 0.6, 'Ile': 0.76, 'Lys': 0.45, 'Leu': 0.68, 'Met': 0.62, 'Asn': 0.29, 'Pro': 0.32, 'Gln': 0.33, 'Arg': 0.83, 'Ser': 0.29, 'Thr': 0.36, 'Val': 0.56, 'Trp': 1.0, 'Tyr': 0.96}

### Exact Definition of Official Property 41
- **Row Index:** `41`
- **Property Name:** `-TdSc`
- **Physical Meaning:** Conformational entropy change in coil / unfolded state (normalized 0 to 1).
- **Exact Values across 20 Amino Acids:**
{'Property': '-TdSc', 'Ala': 0.78, 'Asp': 0.83, 'Cys': 0.34, 'Glu': 0.79, 'Phe': 0.0, 'Gly': 0.98, 'His': 0.6, 'Ile': 0.52, 'Lys': 0.84, 'Leu': 0.56, 'Met': 0.33, 'Asn': 1.0, 'Pro': 0.76, 'Gln': 0.95, 'Arg': 0.95, 'Ser': 0.76, 'Thr': 0.72, 'Val': 0.61, 'Trp': 0.1, 'Tyr': 0.09}

---

## 3. Verification Against train_new.csv
Across all 2,067 double-stranded mutations in the recovered `train_new.csv`:
- `train_new['37.2'] == round(data[37][wt] - data[37][mut], 2)`: **100.0% match** (2067 / 2067 rows).
- `train_new['41'] == data[41][mut]`: **100.0% match** (2067 / 2067 rows).
- Max absolute error: `< 1e-15`.

**Conclusion:** The missing 49-property file has been recovered from the official web server and verified against both `pdpredict_new_github.py` source indexing and the 2,067 ground-truth rows in `train_new.csv`.
