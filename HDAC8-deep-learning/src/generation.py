"""
De novo molecule generation using SELFIES-based genetic algorithm
"""

import random
import numpy as np
import selfies as sf
from rdkit import Chem
from rdkit.Chem import Descriptors
from tqdm import tqdm

def safe_check_selfies(selfies_str):
    """Validate SELFIES string"""
    try:
        decoded = sf.decoder(selfies_str)
        if decoded is None:
            return False
        re_encoded = sf.encoder(decoded)
        return re_encoded is not None
    except:
        return False

def safe_check_lipinski(smi):
    """Check Lipinski's Rule of Five"""
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return False
        return (Descriptors.MolWt(mol) <= 500 and 
                Descriptors.MolLogP(mol) <= 5 and 
                Descriptors.NumHDonors(mol) <= 5 and 
                Descriptors.NumHAcceptors(mol) <= 10)
    except:
        return False

def elite_block_swap(sf1, sf2):
    """Elite block swap genetic operator"""
    try:
        sf1, sf2 = str(sf1), str(sf2)
        cut1, cut2 = len(sf1)//3, len(sf2)//3
        child = sf1[:cut1] + sf2[cut2:]
        return [child] if safe_check_selfies(child) else []
    except:
        return []

def multi_point_crossover(sf1, sf2):
    """Multi-point crossover genetic operator"""
    try:
        t1 = list(sf.split_selfies(str(sf1)))
        t2 = list(sf.split_selfies(str(sf2)))
        if len(t1) < 3 or len(t2) < 3:
            return []
        p1 = random.randint(1, len(t1)-2)
        p2 = random.randint(1, len(t2)-2)
        child = sf.join_selfies(t1[:p1] + t2[p2:])
        return [child] if safe_check_selfies(child) else []
    except:
        return []

def transplant_functional_groups(sf1, sf2):
    """Functional group transplantation genetic operator"""
    groups = ['[C][=O][N]', '[N][Branch1][C]', '[C][Branch1][O]', '[c][Ring1][N]']
    try:
        parent = random.choice([str(sf1), str(sf2)])
        tokens = list(sf.split_selfies(parent))
        fg = random.choice(groups)
        fg_tokens = list(sf.split_selfies(fg))
        if len(tokens) > 4 and len(fg_tokens) > 0:
            pos = len(tokens) // 3
            new_tokens = tokens[:pos] + fg_tokens + tokens[pos:]
            child = sf.join_selfies(new_tokens)
            return [child] if safe_check_selfies(child) else []
        return []
    except:
        return []

def smart_mutation(sf_str):
    """Smart mutation genetic operator"""
    try:
        sf_str = str(sf_str)
        tokens = list(sf.split_selfies(sf_str))
        if len(tokens) < 6:
            return []
        
        mutations = []
        for i in range(1, min(5, len(tokens)-1)):
            new_tokens = tokens.copy()
            if '[Branch' not in tokens[i] and random.random() < 0.7:
                new_tokens[i] = new_tokens[i].replace('[C]', '[Branch1][C]')
            else:
                new_tokens[i], new_tokens[i-1] = new_tokens[i-1], new_tokens[i]
            
            mutation = sf.join_selfies(new_tokens)
            if safe_check_selfies(mutation):
                mutations.append(mutation)
                if len(mutations) >= 2:
                    break
        return mutations
    except:
        return []

def predict_batch(model, features_list, batch_size=64):
    """Batch prediction with model"""
    import torch
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.eval()
    predictions = []
    
    for i in range(0, len(features_list), batch_size):
        batch_feats = features_list[i:i+batch_size]
        batch_tensor = torch.tensor(np.array(batch_feats), dtype=torch.float32).to(device)
        with torch.no_grad():
            batch_pred = model(batch_tensor).cpu().numpy()
        predictions.extend(batch_pred)
    
    return np.array(predictions)

def generate_molecules(model, X_train, y_train, smiles_train, 
                       n_recombinations=20000, high_threshold=9.80, 
                       near_threshold=9.40):
    """
    Generate novel molecules using genetic algorithm
    
    Args:
        model: Trained model
        X_train: Training features
        y_train: Training targets
        smiles_train: Training SMILES
        n_recombinations: Number of attempts
        high_threshold: High confidence threshold
        near_threshold: Near hit threshold
        
    Returns:
        list: List of (SMILES, score) tuples
    """
    
    # Convert SMILES to SELFIES
    selfies_train = []
    for smi in smiles_train:
        try:
            sf_str = sf.encoder(smi)
            if safe_check_selfies(sf_str):
                selfies_train.append(sf_str)
        except:
            continue
    
    # Create elite pool
    scores = predict_batch(model, X_train)
    top_idx = np.argsort(scores)[-50:]
    elite_selfies = [selfies_train[i] for i in top_idx]
    
    seen_smiles = set(smiles_train)
    hits = []
    near_hits = []
    
    print(f"Elite pool size: {len(elite_selfies)}")
    
    for _ in tqdm(range(n_recombinations), desc="Generating"):
        p1, p2 = random.choices(elite_selfies, k=2)
        
        # Apply genetic operators
        children = []
        children.extend(elite_block_swap(p1, p2))
        children.extend(multi_point_crossover(p1, p2))
        children.extend(transplant_functional_groups(p1, p2))
        children.extend(smart_mutation(p1))
        children.extend(smart_mutation(p2))
        
        for child_sf in children:
            try:
                if not safe_check_selfies(child_sf):
                    continue
                child_smi = sf.decoder(child_sf)
                if child_smi in seen_smiles or len(child_smi) > 150:
                    continue
                
                # Calculate features
                from .feature_extraction import calc_descriptors, calc_fingerprint
                mol = Chem.MolFromSmiles(child_smi)
                if mol is None:
                    continue
                
                desc = calc_descriptors(mol)
                if np.isnan(desc).any():
                    continue
                
                fp = calc_fingerprint(mol)
                feat = np.concatenate([desc, fp]).astype(np.float32)
                
                score = predict_batch(model, [feat])[0]
                
                if score > high_threshold and safe_check_lipinski(child_smi):
                    hits.append((child_smi, score))
                    seen_smiles.add(child_smi)
                elif score > near_threshold and safe_check_lipinski(child_smi):
                    near_hits.append((child_smi, score))
                    
            except:
                continue
        
        if len(hits) >= 100:
            break
    
    # Combine and sort
    all_hits = hits + near_hits[:50]
    return sorted(all_hits, key=lambda x: x[1], reverse=True)