import os, re, sys
import pandas as pd
from bs4 import BeautifulSoup

def parse_pronab_file(raw_filepath, output_csv_path):
    if not os.path.exists(raw_filepath):
        print(f"Error: Raw file not found at {raw_filepath}")
        return None

    with open(raw_filepath, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()

    records = []

    # Check if raw file is HTML or CSV/TSV
    if '<table' in content.lower():
        soup = BeautifulSoup(content, 'html.parser')
        tables = soup.find_all('table')
        for t in tables:
            rows = t.find_all('tr')
            if len(rows) > 5:
                header_cells = [th.get_text(strip=True) for th in rows[0].find_all(['th', 'td'])]
                for row in rows[1:]:
                    cells = [td.get_text(strip=True) for td in row.find_all(['td', 'th'])]
                    if len(cells) == len(header_cells):
                        records.append(dict(zip(header_cells, cells)))
                    elif len(cells) > 3:
                        records.append({f"col_{i}": val for i, val in enumerate(cells)})
        df = pd.DataFrame(records)
    else:
        sep = '\t' if '\t' in content.splitlines()[0] else ','
        import io
        df = pd.read_csv(io.StringIO(content), sep=sep)

    print(f"Loaded {len(df)} records from raw file.")
    
    col_map = {
        'Entry_Id': 'Entry_ID',
        'Entry Id': 'Entry_ID',
        'Entry ID': 'Entry_ID',
        'ProNAB_ID': 'Entry_ID',
        'Protein_Name': 'Protein',
        'Protein': 'Protein',
        'Mutation_protein': 'Protein_Mutation',
        'Mutation': 'Protein_Mutation',
        'Swissprot_id': 'UniProt',
        'UniProt': 'UniProt',
        'Nucleic_acid_Name': 'Nucleic_Acid',
        'Nucleic Acid': 'Nucleic_Acid',
        'Type_nuc': 'Nucleic_Acid_Type',
        'NA Type': 'Nucleic_Acid_Type',
        'PDB_complex': 'PDB_Complex',
        'PDB': 'PDB_Complex',
        'PDB ID': 'PDB_Complex',
        'dG_wild': 'DeltaG',
        'ΔG': 'DeltaG',
        'ddG': 'DeltaDeltaG',
        'ΔΔG': 'DeltaDeltaG',
        'Temperature': 'Temperature',
        'T': 'Temperature',
        'pH': 'pH',
        'Method': 'Experimental_Method',
        'Pubmed': 'PubMed_ID',
        'PubMed ID': 'PubMed_ID'
    }

    for orig, target in col_map.items():
        if orig in df.columns:
            df.rename(columns={orig: target}, inplace=True)

    if 'Protein_Mutation' in df.columns:
        def parse_mut(m):
            if not isinstance(m, str):
                return pd.Series([None, None, None])
            match = re.match(r'([A-Za-z]+)\s*([0-9]+)\s*([A-Za-z]+)', m.strip())
            if match:
                return pd.Series([match.group(1), int(match.group(2)), match.group(3)])
            return pd.Series([None, None, None])

        if 'WT_Residue' not in df.columns or 'Position' not in df.columns or 'Mutant_Residue' not in df.columns:
            mut_df = df['Protein_Mutation'].apply(parse_mut)
            mut_df.columns = ['WT_Residue', 'Position', 'Mutant_Residue']
            df = pd.concat([df, mut_df], axis=1)

    df.to_csv(output_csv_path, index=False)
    print(f"Processed dataset written to {output_csv_path}")
    return df

if __name__ == '__main__':
    raw_path = 'A:/project/data/raw/pronab_protein_dna_single_mutations_raw.csv'
    if not os.path.exists(raw_path):
        raw_path = 'A:/project/data/raw/pronab_protein_dna_single_mutations_raw.html'
    out_path = 'A:/project/data/processed/pronab_protein_dna_single_mutations.csv'
    parse_pronab_file(raw_path, out_path)
