#!/usr/bin/env python3
"""
Main pipeline: Feature extraction, model training, evaluation, and visualization
"""

import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import torch
import warnings
warnings.filterwarnings("ignore")

from src.feature_extraction import extract_features_batch
from src.model import MolecularNN
from src.train import train_nn
from src.evaluate import evaluate_nn, generate_figures, generate_tables
from src.data_utils import load_data, prepare_dataset

def main():
    """Run the complete pipeline"""
    
    print("=" * 70)
    print("HDAC8 INHIBITOR DISCOVERY PIPELINE")
    print("=" * 70)
    print("\n[1] Loading data...")
    
    # Load data
    df = load_data()
    print(f"    Loaded {len(df)} compounds")
    
    print("\n[2] Extracting features...")
    X, y, valid_indices = extract_features_batch(df['smiles'].tolist(), df['pic50'].values)
    print(f"    Extracted features for {len(X)} compounds")
    print(f"    Feature dimension: {X.shape[1]}")
    
    print("\n[3] Splitting data (80/20)...")
    X_train, X_test, y_train, y_test = prepare_dataset(X, y)
    print(f"    Training set: {len(X_train)} compounds")
    print(f"    Test set: {len(X_test)} compounds")
    
    print("\n[4] Training model...")
    model = train_nn(X_train, y_train, X_train.shape[1])
    print("    ✅ Training complete")
    
    print("\n[5] Evaluating model...")
    preds_test, r2, rmse = evaluate_nn(model, X_test, y_test)
    print(f"    Test set R²: {r2:.4f}")
    print(f"    Test set RMSE: {rmse:.4f}")
    
    print("\n[6] Generating figures and tables...")
    df_test = df.iloc[valid_indices[-len(y_test):]].copy()
    generate_figures(df_test, preds_test)
    generate_tables(df_test, preds_test)
    print("    ✅ Figures and tables generated")
    
    print("\n[7] Saving model...")
    os.makedirs('results/models', exist_ok=True)
    torch.save(model.state_dict(), 'results/models/main_model.pt')
    print("    ✅ Model saved")
    
    print("\n" + "=" * 70)
    print("✅ PIPELINE COMPLETE")
    print("=" * 70)
    print(f"\n📊 Results Summary:")
    print(f"   - Dataset: {len(df)} compounds")
    print(f"   - Features: {X.shape[1]} dimensions")
    print(f"   - Test R²: {r2:.4f}")
    print(f"   - Test RMSE: {rmse:.4f}")
    print(f"\n📁 Outputs:")
    print(f"   - Figures: results/figures/")
    print(f"   - Tables: results/tables/")
    print(f"   - Model: results/models/main_model.pt")

if __name__ == "__main__":
    main()