# PDA-MutPred Feature Trace & Code Evidence Document

## 1. Trace Methodology
Each feature proposed for the reproduction of PDA-MutPred (Harini et al., *Int. J. Biol. Macromol.* 2026) is cross-referenced below against:
1. **Paper Description:** Text, equations, and tables in the primary publication and companion literature from the same laboratory (PDA-PreD, PRA-Mut-Pred, ProNAB).
2. **Official Code Evidence:** Concrete code paths, reference tables (`aa_20vdrch.csv`, `dna_4vdrch.csv`, `potential_res.csv`, `rotabase.txt`, `x3dna-dssr`), and scripts in `https://github.com/Harinikannan98/PDA-Mut-Pred`.

---

## 2. Feature Trace Table

| # | Feature | Paper Definition | Code Evidence | Formula / Calculation | Units | Required Input |
|---|---|---|---|---|---|---|
| **1** | Total Atomic Contacts ($N_{contact}$) | Number of atomic contacts between mutated residue and DNA | `pdpredict_new_github.py:230-231` (`aa_20vdrch.csv`, `dna_4vdrch.csv`) | $\sum_{i \in 	ext{res}} \sum_{j \in 	ext{DNA}} \mathbb{I}(d_{ij} \le r_i + r_j + 0.5	ext{ \AA})$ | Count ($\ge 0$) | Bound PDB Complex |
| **2** | C-C Contacts ($N_{CC}$) | Carbon-Carbon interface contacts | `aa_20vdrch.csv`, `dna_4vdrch.csv` atom matrices | $\sum \mathbb{I}(d(	ext{C}_i, 	ext{C}_j) \le r_{	ext{C}} + r_{	ext{C}} + 0.5	ext{ \AA})$ | Count ($\ge 0$) | Bound PDB Complex |
| **3** | C-N Contacts ($N_{CN}$) | Carbon-Nitrogen interface contacts | `aa_20vdrch.csv`, `dna_4vdrch.csv` atom matrices | $\sum \mathbb{I}(d(	ext{C}_i, 	ext{N}_j) \le r_{	ext{C}} + r_{	ext{N}} + 0.5	ext{ \AA})$ | Count ($\ge 0$) | Bound PDB Complex |
| **4** | C-O Contacts ($N_{CO}$) | Carbon-Oxygen interface contacts | `aa_20vdrch.csv`, `dna_4vdrch.csv` atom matrices | $\sum \mathbb{I}(d(	ext{C}_i, 	ext{O}_j) \le r_{	ext{C}} + r_{	ext{O}} + 0.5	ext{ \AA})$ | Count ($\ge 0$) | Bound PDB Complex |
| **5** | N-N Contacts ($N_{NN}$) | Nitrogen-Nitrogen interface contacts | `aa_20vdrch.csv`, `dna_4vdrch.csv` atom matrices | $\sum \mathbb{I}(d(	ext{N}_i, 	ext{N}_j) \le r_{	ext{N}} + r_{	ext{N}} + 0.5	ext{ \AA})$ | Count ($\ge 0$) | Bound PDB Complex |
| **6** | N-O Contacts ($N_{NO}$) | Nitrogen-Oxygen interface contacts | `aa_20vdrch.csv`, `dna_4vdrch.csv` atom matrices | $\sum \mathbb{I}(d(	ext{N}_i, 	ext{O}_j) \le r_{	ext{N}} + r_{	ext{O}} + 0.5	ext{ \AA})$ | Count ($\ge 0$) | Bound PDB Complex |
| **7** | O-O Contacts ($N_{OO}$) | Oxygen-Oxygen interface contacts | `aa_20vdrch.csv`, `dna_4vdrch.csv` atom matrices | $\sum \mathbb{I}(d(	ext{O}_i, 	ext{O}_j) \le r_{	ext{O}} + r_{	ext{O}} + 0.5	ext{ \AA})$ | Count ($\ge 0$) | Bound PDB Complex |
| **8** | C-P Contacts ($N_{CP}$) | Carbon-Phosphorus interface contacts | `aa_20vdrch.csv`, `dna_4vdrch.csv` atom matrices | $\sum \mathbb{I}(d(	ext{C}_i, 	ext{P}_j) \le r_{	ext{C}} + r_{	ext{P}} + 0.5	ext{ \AA})$ | Count ($\ge 0$) | Bound PDB Complex |
| **9** | N-P Contacts ($N_{NP}$) | Nitrogen-Phosphorus interface contacts | `aa_20vdrch.csv`, `dna_4vdrch.csv` atom matrices | $\sum \mathbb{I}(d(	ext{N}_i, 	ext{P}_j) \le r_{	ext{N}} + r_{	ext{P}} + 0.5	ext{ \AA})$ | Count ($\ge 0$) | Bound PDB Complex |
| **10** | O-P Contacts ($N_{OP}$) | Oxygen-Phosphorus interface contacts | `aa_20vdrch.csv`, `dna_4vdrch.csv` atom matrices | $\sum \mathbb{I}(d(	ext{O}_i, 	ext{P}_j) \le r_{	ext{O}} + r_{	ext{P}} + 0.5	ext{ \AA})$ | Count ($\ge 0$) | Bound PDB Complex |
| **11** | Statistical Potential ($E_{pot}$) | Knowledge-based residue-base energy | `pdpredict_new_github.py:232`, `potential_res.csv` | $\sum_{j \in 	ext{DNA}} M(WT, 	ext{Base}_j)$ | Energy score | Bound PDB Complex |
| **12** | Side-chain H-bonds ($N_{HB,side}$) | Polar contacts between residue side-chain and DNA | `pdpredict_new_github.py:228` (`hbplus` binary invocation) | $d(	ext{Donor}, 	ext{Acceptor}) \le 3.5	ext{ \AA}$, $	heta \ge 120^\circ$ | Count ($\ge 0$) | Bound PDB Complex |
| **13** | Backbone H-bonds ($N_{HB,back}$) | Local backbone hydrogen bonds | `pdpredict_new_github.py:228` (`hbplus` binary invocation) | $d(	ext{N}, 	ext{O}) \le 3.5	ext{ \AA}$, $	heta \ge 120^\circ$ | Count ($\ge 0$) | Bound PDB Complex |
| **14** | Bound RSA ($RSA_{complex}$) | Relative solvent accessibility in complex | `pdpredict_new_github.py:220,234` (`naccess` binary) | $(ASA_{complex} / 	ext{MaxASA}_{WT}) 	imes 100$ | Percentage ($0-100\%$) | `{pdb}.pdb` |
| **15** | Free RSA ($RSA_{free}$) | Relative solvent accessibility in isolated protein | `pdpredict_new_github.py:205` (`apo_{pdb}.pdb` extraction) | $(ASA_{free} / 	ext{MaxASA}_{WT}) 	imes 100$ | Percentage ($0-100\%$) | `apo_{pdb}.pdb` |
| **16** | Burial Area ($\Delta ASA_{bind}$) | Surface area buried upon binding | `pdpredict_new_github.py:204-205` (apo vs complex difference) | $ASA_{free} - ASA_{complex}$ | $	ext{\AA}^2$ | Both PDB files |
| **17** | Secondary Structure ($SS$) | Conformational state (Helix, Sheet, Turn, Coil) | `pdpredict_new_github.py:227,237` (`dssp` binary invocation) | DSSP hydrogen-bond pattern assignment | 4-dim One-Hot | Bound PDB Complex |
| **18** | Folding Stability ($\Delta\Delta G_{fold}$) | Intrinsic protein stability shift | `pdpredict_new_github.py:218-219` (`foldx`, `rotabase.txt`) | $\Delta G_{fold}(	ext{Mutant}) - \Delta G_{fold}(	ext{WT})$ | $	ext{kcal/mol}$ | `{pdb}.pdb` + Mutation |
| **19** | Hydropathy Shift ($\Delta Hydro$) | Hydrophobicity change | Paper-described; standard Kyte-Doolittle scale | $Hydro(	ext{Mut}) - Hydro(	ext{WT})$ | Dimensionless | WT, Mutant AA |
| **20** | Volume Shift ($\Delta Vol$) | Side-chain volume change | Paper-described; standard Zamyatnin scale | $Vol(	ext{Mut}) - Vol(	ext{WT})$ | $	ext{\AA}^3$ | WT, Mutant AA |
| **21** | Charge Shift ($\Delta Charge$) | Formal charge difference | Paper-described; formal charges at pH 7.0 | $Charge(	ext{Mut}) - Charge(	ext{WT})$ | Integer ($-2$ to $+2$) | WT, Mutant AA |
| **22** | Isoelectric Shift ($\Delta pI$) | Isoelectric point difference | Paper-described; standard pI scale | $pI(	ext{Mut}) - pI(	ext{WT})$ | Dimensionless | WT, Mutant AA |
| **23** | Molecular Weight Shift ($\Delta MW$) | Mass difference | Paper-described; standard AA molecular weights | $MW(	ext{Mut}) - MW(	ext{WT})$ | $	ext{Da}$ | WT, Mutant AA |
| **24** | Closeness Centrality ($C_{close}$) | Global network communication efficiency | `pdpredict_new_github.py:14,16` (`networkx`, `biographs`) | $(N-1) / \sum_{u 
e v} d(v,u)$ on $C_lpha$ graph ($<7	ext{ \AA}$) | Dimensionless ($0-1$) | Bound PDB Complex |
| **25** | Degree Centrality ($C_{deg}$) | Local residue contact coordination | `pdpredict_new_github.py:14` (`networkx`) | $	ext{degree}(v) / (N-1)$ on $C_lpha$ graph ($<7	ext{ \AA}$) | Dimensionless ($0-1$) | Bound PDB Complex |
| **26** | Betweenness Centrality ($C_{bet}$) | Bottleneck load-bearing capacity | `pdpredict_new_github.py:14` (`networkx`) | $\sum_{s 
e v 
e t} (\sigma_{st}(v) / \sigma_{st})$ | Dimensionless ($0-1$) | Bound PDB Complex |
| **27** | DNA Topology ($DNA_{ds}$) | DNA strandedness (Double vs Single) | `pdpredict_new_github.py:229,250` (`x3dna-dssr --pair-only`) | $\mathbb{I}(	ext{BasePairs} > 1)$ | Binary ($0/1$) | Bound PDB Complex |
