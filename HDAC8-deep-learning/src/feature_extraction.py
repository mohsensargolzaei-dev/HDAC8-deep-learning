"""
Molecular feature extraction module
"""

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, AllChem, DataStructs, rdMolDescriptors

# Constants
FP_BITS = 1024
DESCRIPTOR_NAMES = [
    'MolWt', 'MolLogP', 'TPSA', 'NumRotatableBonds',
    'NumHBD', 'NumHBA', 'NumAromaticRings', 'NumAliphaticRings',
    'FractionCSP3'
]

def calc_descriptors(mol):
    """
    Calculate RDKit descriptors for a molecule
    
    Args:
        mol: RDKit molecule object
        
    Returns:
        np.array: Array of 9 descriptor values
    """
    try:
        desc = [
            Descriptors.MolWt(mol),
            Descriptors.MolLogP(mol),
            Descriptors.TPSA(mol),
            rdMolDescriptors.CalcNumRotatableBonds(mol),
            rdMolDescriptors.CalcNumHBD(mol),
            rdMolDescriptors.CalcNumHBA(mol),
            rdMolDescriptors.CalcNumAromaticRings(mol),
            rdMolDescriptors.CalcNumAliphaticRings(mol),
            rdMolDescriptors.CalcFractionCSP3(mol)
        ]
    except Exception:
        desc = [np.nan] * 9
    return np.array(desc, dtype=np.float32)

def calc_fingerprint(mol, radius=2, n_bits=FP_BITS):
    """
    Calculate Morgan fingerprint for a molecule
    
    Args:
        mol: RDKit molecule object
        radius (int): Morgan fingerprint radius
        n_bits (int): Number of fingerprint bits
        
    Returns:
        np.array: Binary fingerprint array
    """
    try:
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        arr = np.zeros((n_bits,), dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fp, arr)
        return arr
    except Exception:
        return np.zeros((n_bits,), dtype=np.float32)

def extract_features_batch(smiles_list, y_values=None):
    """
    Extract features for a batch of SMILES strings
    
    Args:
        smiles_list: List of SMILES strings
        y_values: Optional target values
        
    Returns:
        tuple: (X, y, valid_indices)
    """
    features = []
    valid_indices = []
    valid_y = []
    
    for i, smi in enumerate(smiles_list):
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is None or mol.GetNumAtoms() == 0:
                continue
            
            desc = calc_descriptors(mol)
            if np.isnan(desc).any():
                continue
            
            fp = calc_fingerprint(mol)
            vec = np.concatenate([desc, fp]).astype(np.float32)
            features.append(vec)
            valid_indices.append(i)
            if y_values is not None:
                valid_y.append(y_values[i])
                
        except Exception as e:
            continue
    
    X = np.array(features, dtype=np.float32) if features else np.empty((0, FP_BITS + 9))
    
    if y_values is not None:
        return X, np.array(valid_y, dtype=np.float32), valid_indices
    return X, valid_indices