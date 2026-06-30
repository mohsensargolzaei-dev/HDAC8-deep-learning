#!/usr/bin/env python3
"""
Main data retrieval script for HDAC8 inhibitors from ChEMBL
"""

import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.raw.chembl_download import download_chembl_data

if __name__ == "__main__":
    print("=" * 70)
    print("HDAC8 DATA RETRIEVAL FROM ChEMBL")
    print("=" * 70)
    print("\nTarget: CHEMBL3192 (HDAC8; Homo sapiens)")
    print("Activity type: IC50")
    print("Conversion: IC50 (nM) → pIC50 = -log10(IC50 * 1e-9)\n")
    
    df = download_chembl_data()
    
    print("\n" + "=" * 70)
    print("✅ DATA RETRIEVAL COMPLETE")
    print("=" * 70)