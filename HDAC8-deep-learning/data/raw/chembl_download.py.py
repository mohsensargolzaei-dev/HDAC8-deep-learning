#!/usr/bin/env python3
"""
ChEMBL Data Download Script

Downloads HDAC8 bioactivity data from ChEMBL database (CHEMBL3192)
"""

import pandas as pd
from chembl_webresource_client.new_client import new_client
import time
import os

def download_chembl_data():
    """
    Download HDAC8 bioactivity data from ChEMBL
    """
    print("=" * 60)
    print("Downloading HDAC8 data from ChEMBL...")
    print("=" * 60)
    
    # Connect to ChEMBL
    activity = new_client.activity
    molecule = new_client.molecule
    
    # Query for HDAC8 (CHEMBL3192)
    print("\n[1] Querying ChEMBL for HDAC8 activity data...")
    activities = activity.filter(
        target_chembl_id='CHEMBL3192',
        standard_type='IC50'
    )
    
    # Convert to DataFrame
    print("[2] Converting to DataFrame...")
    df_activities = pd.DataFrame(activities)
    
    # Filter for valid values
    print("[3] Filtering for valid values...")
    df_filtered = df_activities[
        (df_activities['standard_value'].notna()) &
        (df_activities['standard_value'] > 0)
    ].copy()
    
    # Extract SMILES
    print("[4] Extracting SMILES strings...")
    smiles_list = []
    for idx, row in df_filtered.iterrows():
        try:
            if 'molecule_chembl_id' in row:
                mol = molecule.get(row['molecule_chembl_id'])
                if mol and 'molecule_structures' in mol:
                    smiles = mol['molecule_structures'].get('canonical_smiles')
                    if smiles:
                        smiles_list.append(smiles)
                    else:
                        smiles_list.append(None)
                else:
                    smiles_list.append(None)
            else:
                smiles_list.append(None)
        except Exception as e:
            print(f"Error processing row {idx}: {e}")
            smiles_list.append(None)
        
        # Rate limiting
        if idx % 50 == 0:
            time.sleep(0.5)
    
    df_filtered['smiles'] = smiles_list
    
    # Remove rows with no SMILES
    df_filtered = df_filtered[df_filtered['smiles'].notna()]
    
    # Convert IC50 to pIC50
    print("[5] Converting IC50 to pIC50...")
    df_filtered['pic50'] = -np.log10(df_filtered['standard_value'] * 1e-9)
    
    # Keep relevant columns
    final_df = df_filtered[['smiles', 'pic50']].copy()
    final_df = final_df.drop_duplicates(subset=['smiles'])
    
    # Create output directory
    os.makedirs('../processed', exist_ok=True)
    
    # Save to CSV
    output_path = '../processed/CHEMBL3192_bioactivity.csv'
    final_df.to_csv(output_path, index=False)
    
    print(f"\n✅ Done! Saved {len(final_df)} compounds to {output_path}")
    print(f"   pIC50 range: {final_df['pic50'].min():.2f} - {final_df['pic50'].max():.2f}")
    print(f"   Mean pIC50: {final_df['pic50'].mean():.2f} ± {final_df['pic50'].std():.2f}")
    
    return final_df

if __name__ == "__main__":
    import numpy as np
    df = download_chembl_data()