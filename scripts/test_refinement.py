"""
Test script for mutant structure refinement.
"""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import pandas as pd
from src.preprocessing.sidechain_refinement import SidechainRefinementEngine

def main():
    engine = SidechainRefinementEngine()
    df = pd.read_csv('data/processed/mutation_structure_mapping_v2.csv')

    print("Testing first 5 mutations:")
    for i in range(5):
        row = df.iloc[i]
        res = engine.process_mutation(
            row, 
            'data/raw/pdb', 
            'data/processed/structures/wt', 
            'data/processed/structures/raw_mutant', 
            'data/processed/structures/relaxed_mutant'
        )
        print(f"  {res['Entry_ID']} {res['Mutation']}: Raw severe {res['Raw_Severe_Clashes']} -> Rel severe {res['Relaxed_Severe_Clashes']} (Min dist: {res['Raw_Min_Distance_A']} -> {res['Relaxed_Min_Distance_A']} A) Flag: {res['Quality_Flag']}")

    # Test rows 520 to 523
    print("\nTesting rows 520 to 523 (forward and reverse transition):")
    for i in [520, 521, 522, 523]:
        row = df.iloc[i]
        res = engine.process_mutation(
            row, 
            'data/raw/pdb', 
            'data/processed/structures/wt', 
            'data/processed/structures/raw_mutant', 
            'data/processed/structures/relaxed_mutant'
        )
        print(f"  {res['Entry_ID']} {res['Mutation']} ({row['Structure_State']}): Raw severe {res['Raw_Severe_Clashes']} -> Rel severe {res['Relaxed_Severe_Clashes']} Flag: {res['Quality_Flag']}")

if __name__ == '__main__':
    main()
