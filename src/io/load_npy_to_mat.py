#!/usr/bin/env python
"""
Load NPY file (containing SMAL parameters) and convert to MAT format for MATLAB

Usage:
    python load_npy_to_mat.py <input_npy_file> <output_mat_file>
"""

import sys
import numpy as np
from scipy.io import savemat

def load_npy_to_mat(npy_file, mat_file):
    """Load NPY file and save as MAT file"""
    try:
        # Load NPY file (should contain a dictionary)
        data = np.load(npy_file, allow_pickle=True).item()
        
        # Expected keys: 'joints', 'poses', 'trans', 'betas'
        # Data format from SMAL:
        #   - joints: (N_frames, 3, 35) - 3D joint positions
        #   - poses: (N_frames, 105) - full pose (global_orient (3) + body_pose (102))
        #   - trans: (N_frames, 3) - translation
        #   - betas: (41, N_frames) - shape parameters (TRANSPOSED)
        
        output_data = {}
        
        if 'trans' in data:
            output_data['trans'] = data['trans'].astype(np.float64)
        else:
            raise ValueError("Missing 'trans' field in NPY file")
        
        if 'poses' in data:
            output_data['poses'] = data['poses'].astype(np.float64)
        else:
            raise ValueError("Missing 'poses' field in NPY file")
        
        if 'betas' in data:
            # Keep original shape - MATLAB will transpose if needed
            output_data['betas'] = data['betas'].astype(np.float64)
        else:
            raise ValueError("Missing 'betas' field in NPY file")
        
        if 'joints' in data:
            output_data['joints'] = data['joints'].astype(np.float64)
        else:
            # Create empty joints if not available
            n_frames = output_data['trans'].shape[0]
            output_data['joints'] = np.zeros((n_frames, 3, 35), dtype=np.float64)
        
        # Save as MAT file
        savemat(mat_file, output_data, do_compression=True)
        
        # Print info
        print(f"Successfully converted {npy_file} to {mat_file}")
        print(f"  trans: {output_data['trans'].shape}")
        print(f"  poses: {output_data['poses'].shape}")
        print(f"  betas: {output_data['betas'].shape}")
        print(f"  joints: {output_data['joints'].shape}")
        
        return 0
        
    except Exception as e:
        print(f"Error converting NPY to MAT: {str(e)}", file=sys.stderr)
        return 1

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python load_npy_to_mat.py <input_npy_file> <output_mat_file>")
        sys.exit(1)
    
    npy_file = sys.argv[1]
    mat_file = sys.argv[2]
    
    exit_code = load_npy_to_mat(npy_file, mat_file)
    sys.exit(exit_code)

