"""
Model evaluation and visualization functions
"""

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import r2_score, mean_squared_error
import os

def evaluate_nn(model, X_test, y_test):
    """
    Evaluate the neural network on test data
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test targets
        
    Returns:
        tuple: (predictions, R², RMSE)
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.eval()
    
    with torch.no_grad():
        X_t = torch.tensor(X_test, dtype=torch.float32).to(device)
        preds = model(X_t).cpu().numpy()
    
    r2 = r2_score(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    
    return preds, r2, rmse

def generate_figures(df_test, preds):
    """
    Generate all figures for the manuscript
    
    Args:
        df_test: Test set DataFrame
        preds: Model predictions
    """
    fig_dir = 'results/figures'
    os.makedirs(fig_dir, exist_ok=True)
    
    residuals = df_test['pic50'] - preds
    
    # Figure 1: Distribution of pIC50
    plt.figure(figsize=(8, 5))
    sns.histplot(df_test['pic50'], bins=30, kde=True)
    plt.title('Distribution of pIC50 (Test Set)')
    plt.xlabel('pIC50')
    plt.ylabel('Density')
    plt.tight_layout()
    plt.savefig(f'{fig_dir}/figure_1.png', dpi=300)
    plt.close()
    
    # Figure 2: Predicted vs Experimental
    plt.figure(figsize=(8, 5))
    sns.scatterplot(x=df_test['pic50'], y=preds)
    plt.xlabel('Experimental pIC50')
    plt.ylabel('Predicted pIC50')
    plt.title('Predicted vs Experimental (Test Set)')
    min_val = min(df_test['pic50'].min(), preds.min())
    max_val = max(df_test['pic50'].max(), preds.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(f'{fig_dir}/figure_2.png', dpi=300)
    plt.close()
    
    # Figure 3: Residuals vs Predicted
    plt.figure(figsize=(8, 5))
    sns.scatterplot(x=preds, y=residuals)
    plt.axhline(0, color='red', linestyle='--')
    plt.xlabel('Predicted pIC50')
    plt.ylabel('Residuals (Experimental - Predicted)')
    plt.title('Residuals vs Predicted (Test Set)')
    plt.tight_layout()
    plt.savefig(f'{fig_dir}/figure_3.png', dpi=300)
    plt.close()
    
    print(f"Figures saved to {fig_dir}/")

def generate_tables(df_test, preds):
    """
    Generate all tables for the manuscript
    
    Args:
        df_test: Test set DataFrame
        preds: Model predictions
    """
    tab_dir = 'results/tables'
    os.makedirs(tab_dir, exist_ok=True)
    
    residuals = df_test['pic50'] - preds
    
    # Table: Test set statistics
    stats = {
        'Metric': ['R²', 'RMSE', 'Mean Residual', 'Std Residual'],
        'Value': [
            r2_score(df_test['pic50'], preds),
            np.sqrt(mean_squared_error(df_test['pic50'], preds)),
            residuals.mean(),
            residuals.std()
        ]
    }
    pd.DataFrame(stats).to_csv(f'{tab_dir}/test_statistics.csv', index=False)
    
    # Table: Residual quartiles
    quartiles = residuals.quantile([0.25, 0.5, 0.75])
    quartiles.to_csv(f'{tab_dir}/residual_quartiles.csv')
    
    print(f"Tables saved to {tab_dir}/")