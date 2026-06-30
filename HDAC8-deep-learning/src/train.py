"""
Model training functions
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

def train_nn(X_train, y_train, input_dim, epochs=100, lr=0.001, batch_size=64):
    """
    Train the neural network
    
    Args:
        X_train: Training features
        y_train: Training targets
        input_dim: Feature dimension
        epochs (int): Number of training epochs
        lr (float): Learning rate
        batch_size (int): Batch size
        
    Returns:
        MolecularNN: Trained model
    """
    from .model import MolecularNN
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = MolecularNN(input_dim, dropout=0.3).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    # Create data loader
    X_t = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_t = torch.tensor(y_train, dtype=torch.float32).to(device)
    dataset = TensorDataset(X_t, y_t)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(yb)
        
        if (epoch + 1) % 50 == 0:
            avg_loss = epoch_loss / len(dataset)
            print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")
    
    return model

def extrapolation_train(X, y, epochs=100, lr=0.001, batch_size=64):
    """
    Train model with extrapolation bias for molecule generation
    
    Args:
        X: Training features
        y: Training targets
        epochs (int): Number of epochs
        lr (float): Learning rate
        batch_size (int): Batch size
        
    Returns:
        MolecularNN: Trained model with extrapolation bias
    """
    from .model import MolecularNN
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Use lower dropout for extrapolation
    model = MolecularNN(X.shape[1], dropout=0.1).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    criterion = nn.MSELoss(reduction='none')
    
    # Weight top 10% molecules more heavily
    y_tensor = torch.tensor(y, dtype=torch.float32)
    weights = torch.ones_like(y_tensor)
    top10_mask = y > np.percentile(y, 90)
    weights[top10_mask] = 50.0
    
    # Create data loader
    X_t = torch.tensor(X, dtype=torch.float32).to(device)
    dataset = TensorDataset(X_t, y_tensor, weights)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    training_max = y.max()
    print(f"Training max pIC50: {training_max:.2f}")
    
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for xb, yb, wb in loader:
            xb, yb, wb = xb.to(device), yb.to(device), wb.to(device)
            optimizer.zero_grad()
            
            pred = model(xb)
            
            # Extrapolation bias
            bias_target = training_max + 2.0
            bias_loss = 2.0 * nn.functional.mse_loss(pred, torch.full_like(pred, bias_target))
            main_loss = (criterion(pred, yb) * wb).mean()
            loss = main_loss + bias_loss
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
        
        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(loader):.3f}")
    
    return model