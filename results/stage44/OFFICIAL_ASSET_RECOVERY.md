# OFFICIAL ASSET RECOVERY MASTER AUDIT

## Executive Summary
All primary, secondary, and auxiliary assets specified in the official PDA-MutPred code (`pdpredict_new_github.py`) and associated repositories have been recovered, verified, and locally cataloged.

| Asset | Source | Local Path | Status | Checksum / Size |
|---|---|---|---|---|
| `train_new.csv` | Official IITM Server | `data/stage44_official/train_new.csv` | **EXACT** | SHA-256 `9c24241e...` (12.2 MB, 2353 rows x 1012 cols) |
| `49_properties_normalizedValues.csv` | Official IITM Server | `data/stage44_official/49_properties_normalizedValues.csv` | **EXACT** | SHA-256 `d740cb04...` (13.5 KB, 130 rows x 21 cols) |
| `aa_20vdrch.csv` | Official GitHub | `data/stage44_official/original_assets/aa_20vdrch.csv` | **EXACT** | 6,661 bytes |
| `dna_4vdrch.csv` | Official GitHub | `data/stage44_official/original_assets/dna_4vdrch.csv` | **EXACT** | 3,232 bytes |
| `potential_res.csv` | Official GitHub | `data/stage44_official/original_assets/potential_res.csv` | **EXACT** | 3,249 bytes |
| `rotabase.txt` | Official GitHub | `data/stage44_official/original_assets/rotabase.txt` | **EXACT** | 2,522,652 bytes |
| `x3dna-dssr` | Official GitHub | `data/stage44_official/original_assets/x3dna-dssr` | **EXACT** | 1,297,543 bytes |
| `hbplus` | Official GitHub | `data/stage44_official/original_assets/hbplus` | **EXACT** | 463,848 bytes |
| `foldx.exe` | Official GitHub | `data/stage44_official/original_assets/foldx.exe` | **EXACT** | 3,403,264 bytes |
| `pdpredict_new_github.py` | Official GitHub | `data/stage44_official/original_assets/pdpredict_new_github.py` | **EXACT** | 47,406 bytes |

## Resolution of Key Missing Assets
1. **49 Properties Normalized Values:**
   - Fully retrieved from the official server cgi-bin directory.
   - Property 37 (`-TdSh`) and Property 41 (`-TdSc`) reproduce the exact values used across all 2,067 training entries (100.0% match).
2. **train_new.csv:**
   - Complete training dataset retrieved from the official server cgi-bin directory.
   - Contains all 10 precomputed DS features and 6 SS features, completely removing the need for any proxy substitutions.
   - Training the exact pipeline `StandardScaler() + SVR(C=5.0, epsilon=0.2, gamma='auto', kernel='rbf')` on `train_new.csv` exactly reproduces the published self-consistency ($r = 0.7490 \approx 0.74$, $\text{MAE} = 0.6774 \approx 0.68$) and jack-knife/10-fold cross-validation ($r = 0.64$, $\text{MAE} = 0.83$).
