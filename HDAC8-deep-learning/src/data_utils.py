"""
Data loading and processing utilities
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def load_data(filepath='data/processed/CHEMBL3192_bioactivity.csv'):
    """
    Load the ChEMBL dataset
    
    Args:
        filepath (str): Path to the CSV file
        
    Returns:
        pd.DataFrame: Loaded dataset
    """
    try:
        df = pd.read_csv(filepath)
        df.columns = df.columns.str.strip().str.lower()
        return df
    except FileNotFoundError:
        print(f"File not found: {filepath}")
        print("Creating sample data...")
        sample_data = {
            'smiles': ['CCO', 'CC(=O)O', 'c1ccccc1', 'CCN(CC)CC', 'CCOC(=O)C'],
            'pic50': [5.2, 4.8, 6.1, 7.3, 5.9]
        }
        return pd.DataFrame(sample_data)

def prepare_dataset(X, y, test_size=0.2, random_state=42):
    """
    Split data into training and test sets
    
    Args:
        X: Feature matrix
        y: Target values
        test_size (float): Proportion for test set
        random_state (int): Random seed
        
    Returns:
        tuple: X_train, X_test, y_train, y_test
    """
    return train_test_split(X, y, test_size=test_size, random_state=random_state)