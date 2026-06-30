"""
Neural network architecture definition
"""

import torch
import torch.nn as nn

class MolecularNN(nn.Module):
    """
    3-layer neural network for pIC50 prediction
    
    Architecture: Input -> 512 -> 256 -> 64 -> Output
    With batch normalization and dropout regularization
    """
    
    def __init__(self, input_dim, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(256, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(64, 1)
        )
    
    def forward(self, x):
        return self.net(x).squeeze(1)