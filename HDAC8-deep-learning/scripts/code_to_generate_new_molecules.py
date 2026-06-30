#!/usr/bin/env python3
"""
De novo molecule generation using SELFIES-based evolutionary algorithm
"""

import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from src.generation import generate_molecules, extrapolation_train
from src.feature_extraction import extract_features_batch
from src.model import MolecularNN
from src.data_utils import load_data

def main():
    """Generate novel HDAC8 inhibitor candidates"""
    
    print("=" * 70)
    print("DE NOVO MOLECULE GENERATION")
    print("=" * 70)
    
    # Load data
    print("\n[1] Loading training data...")
    df = load_data()
    print(f"    Loaded {len(df)} compounds")
    
    # Extract features
    print("\n[2] Extracting features...")
    X, y, valid_indices = extract_features_batch(df['smiles'].tolist(), df['pic50'].values)
    print(f"    Features: {X.shape[1]} dimensions")
    print(f"    pIC50 range: {y.min():.2f} - {y.max():.2f}")
    
    # Train extrapolation model
    print("\n[3] Training extrapolation model...")
    model = extrapolation_train(X, y, epochs=100)
    print("    ✅ Model trained")
    
    # Generate molecules
    print("\n[4] Generating novel molecules...")
    print("    Using genetic algorithm with SELFIES")
    print("    Threshold: > 9.80 pIC50")
    
    hits = generate_molecules(
        model=model,
        X_train=X,
        y_train=y,
        smiles_train=df['smiles'].tolist(),
        n_recombinations=20000,
        high_threshold=9.80,
        near_threshold=9.40
    )
    
    # Save results
    print("\n[5] Saving results...")
    os.makedirs('results/outputs', exist_ok=True)
    df_hits = pd.DataFrame(hits, columns=['SMILES', 'predicted_pIC50'])
    df_hits.to_csv('results/outputs/top_hits.csv', index=False)
    print(f"    Saved {len(hits)} hits")
    
    # Display top hits
    print("\n" + "=" * 70)
    print("🏆 TOP GENERATED MOLECULES")
    print("=" * 70)
    for i, (smi, score) in enumerate(hits[:10], 1):
        print(f"{i:2d}. pIC50: {score:.3f} | {smi[:60]}")
    
    print(f"\n📁 Output: results/outputs/top_hits.csv")
    print("=" * 70)
    print("✅ GENERATION COMPLETE")

if __name__ == "__main__":
    main()