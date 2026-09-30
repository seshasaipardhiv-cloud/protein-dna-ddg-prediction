"""
Stage 44: Official PDA-MutPred Feature Extraction and Vector Construction.
Implements exact official DS and SS feature extraction with zero proxy substitutions.
"""

import os
import pandas as pd
import numpy as np

# Official DS feature vector definition (pdpredict_new_github.py:1098)
OFFICIAL_DS_FEATURES = [
    '37.2',
    '41',
    'CN_mut_1',
    'NP_wild_1_diff',
    'ON',
    'SC_wild_diff',
    'StabilityGroup2_mut',
    'aa:aa_x',
    'diff_donor',
    'helix dipole'
]

# Official SS feature vector definition (pdpredict_new_github.py:659)
OFFICIAL_SS_FEATURES = [
    'CN_wild_1_diff',
    'Electrostatics_mut',
    'SC_mut_1',
    'SN_mutant',
    'Van der Waals_diff',
    'close'
]

AA_3TO1 = {
    'CYS': 'C', 'ASP': 'D', 'SER': 'S', 'GLN': 'Q', 'LYS': 'K',
    'ILE': 'I', 'PRO': 'P', 'THR': 'T', 'PHE': 'F', 'ASN': 'N',
    'GLY': 'G', 'HIS': 'H', 'LEU': 'L', 'ARG': 'R', 'TRP': 'W',
    'ALA': 'A', 'VAL': 'V', 'GLU': 'E', 'TYR': 'Y', 'MET': 'M'
}

class Gromiha49PropertyTable:
    def __init__(self, table_path=None):
        if table_path is None:
            table_path = os.path.join(
                os.path.dirname(__file__), '..', '..', '..', 'data', 'stage44_official', '49_properties_normalizedValues.csv'
            )
        self.table_path = os.path.abspath(table_path)
        self.df = pd.read_csv(self.table_path)
        
        self.data = {}
        for j in range(len(self.df["Property"])):
            for k in self.df.columns[1:]:
                if j not in self.data:
                    self.data[j] = {}
                self.data[j][AA_3TO1[k.upper()]] = float(self.df.iloc[j][k])
                
    def get_property_37_diff(self, wt_aa: str, mut_aa: str) -> float:
        """
        w1 = data[37][res]
        m1 = data[37][res2]
        diff = round(w1 - m1, 2)
        """
        w1 = self.data[37][wt_aa.upper()]
        m1 = self.data[37][mut_aa.upper()]
        return round(float(w1 - m1), 2)
        
    def get_property_41_mut(self, mut_aa: str) -> float:
        """
        w2 = data[41][res2]
        """
        return float(self.data[41][mut_aa.upper()])
