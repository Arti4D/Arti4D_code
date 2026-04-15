#!/usr/bin/env python3
"""
Motion Loader Module

Handles loading motion data from .mat and .npz files in standardized format.
"""

import os
import numpy as np
import scipy.io as sio
try:
    import h5py
    H5PY_AVAILABLE = True
except ImportError:
    H5PY_AVAILABLE = False


class MotionLoader:
    """Load motion from standardized format (.mat or .npz)"""
    
    @staticmethod
    def load(filepath, field=None):
        """
        Load a single motion file
        
        Args:
            filepath: Path to .mat or .npz file
            field: Optional field name if file contains multiple motions (e.g., 'source', 'target_warped')
            
        Returns:
            dict: Motion data with keys: poses, trans, betas, gender, fps, metadata, label
        """
        ext = os.path.splitext(filepath)[1].lower()
        
        if ext == '.npz':
            data = dict(np.load(filepath, allow_pickle=True))
        elif ext == '.mat':
            # Try scipy.io.loadmat first (for v7 and earlier)
            try:
                data = sio.loadmat(filepath)
            except NotImplementedError as e:
                # v7.3 format (HDF5) - use h5py
                if 'v7.3' in str(e) or 'HDF' in str(e):
                    if not H5PY_AVAILABLE:
                        raise ImportError("h5py is required to read MATLAB v7.3 files. Install with: pip install h5py")
                    data = {}
                    with h5py.File(filepath, 'r') as f:
                        # MATLAB v7.3 stores data in HDF5 format
                        # Field names are stored as references, need to dereference
                        def extract_h5_data(group, prefix=''):
                            result = {}
                            for key in group.keys():
                                if isinstance(group[key], h5py.Group):
                                    result[key] = extract_h5_data(group[key], f"{prefix}{key}/")
                                else:
                                    dataset = group[key]
                                    # Check if it's a reference to another dataset
                                    if dataset.dtype == 'object':
                                        # Reference - follow it
                                        ref = dataset[0]
                                        if isinstance(ref, h5py.Reference):
                                            ref_group = f[ref]
                                            if len(ref_group.shape) == 0:
                                                result[key] = ref_group[()]
                                            else:
                                                result[key] = np.array(ref_group)
                                        else:
                                            result[key] = np.array(dataset)
                                    else:
                                        result[key] = np.array(dataset)
                            return result
                        data = extract_h5_data(f)
                else:
                    raise
        else:
            raise ValueError(f"Unsupported file format: {ext}")
        
        # Auto-detect and extract 'body' field from MATLAB files if it exists
        if ext == '.mat' and 'body' in data and not field:
            field = 'body'
        
        # If field specified (or auto-detected), extract that sub-motion
        if field:
            if field not in data:
                raise ValueError(f"Field '{field}' not found in {filepath}")
            # Handle MATLAB struct arrays
            if hasattr(data[field], 'dtype') and data[field].dtype.names:
                # For structured arrays, access fields directly from the array
                struct_array = data[field]
                sub_data = {}
                for name in struct_array.dtype.names:
                    # Extract field data: struct_array[field_name] gives array, then [0,0] gets scalar/data
                    field_data = struct_array[name][0, 0] if struct_array[name].size > 1 else struct_array[name].item()
                    sub_data[name] = field_data
                data = sub_data
            else:
                data = data[field].item() if data[field].size == 1 else data[field]
        
        # Extract required fields
        poses_raw = np.array(data['poses'], dtype=np.float64)
        trans_raw = np.array(data['trans'], dtype=np.float64)
        betas_raw = np.array(data['betas'], dtype=np.float64)
        
        # Auto-detect model type from data dimensions
        # SMPL-X: 165 pose params (55 joints × 3), 16 betas
        # SMAL: 105 pose params (35 joints × 3), 41 betas
        if poses_raw.ndim == 2:
            pose_dims = poses_raw.shape[1]
        elif poses_raw.ndim == 3:
            pose_dims = poses_raw.shape[1] * poses_raw.shape[2]
        else:
            pose_dims = poses_raw.size // trans_raw.shape[0]
        
        # Detect model type
        if pose_dims == 165:
            model_type = 'smplx'
            num_joints = 55
            num_betas = 16
        elif pose_dims == 105:
            model_type = 'smal'
            num_joints = 35
            num_betas = 41
        else:
            # Default fallback
            model_type = 'unknown'
            num_joints = pose_dims // 3
            num_betas = betas_raw.shape[0] if betas_raw.ndim == 1 else betas_raw.shape[1]
            print(f"Warning: Unknown model type with {pose_dims} pose dims, assuming {num_joints} joints")
        
        # Handle betas based on detected model
        if betas_raw.ndim == 1:
            # Static betas - keep as is
            pass
        elif betas_raw.ndim == 2:
            # Time-varying betas - check if needs transpose
            if betas_raw.shape[0] == num_betas:
                # Shape is (num_betas, N_frames), transpose to (N_frames, num_betas)
                betas_raw = betas_raw.T
            # else already in correct format (N_frames, num_betas)
        else:
            raise ValueError(f"Unexpected betas dimensions: {betas_raw.shape}")
        
        motion = {
            'poses': poses_raw,
            'trans': trans_raw,
            'betas': betas_raw,
            'model_type': model_type,
            'num_joints': num_joints,
            'num_betas': num_betas,
        }
        
        # Handle different pose formats
        if motion['poses'].ndim == 3:  # [N, 3, num_joints] -> convert to [N, num_joints*3]
            N, _, nj = motion['poses'].shape
            motion['poses'] = motion['poses'].reshape(N, -1)
        
        # Ensure correct trans shape
        if motion['trans'].shape == (3, motion['poses'].shape[0]):  # Transposed
            motion['trans'] = motion['trans'].T
        
        # Extract optional fields
        if 'gender' in data:
            try:
                gender_val = data['gender']
                # Handle MATLAB cell array format
                if isinstance(gender_val, np.ndarray) and gender_val.dtype == object:
                    # MATLAB cell array - extract first element
                    if gender_val.size > 0:
                        gender_val = gender_val.flat[0]
                # Handle string array or bytes
                if isinstance(gender_val, bytes):
                    motion['gender'] = gender_val.decode('utf-8')
                elif isinstance(gender_val, str):
                    motion['gender'] = gender_val
                elif hasattr(gender_val, '__len__') and len(gender_val) > 0:
                    if isinstance(gender_val[0], bytes):
                        motion['gender'] = gender_val[0].decode('utf-8')
                    elif isinstance(gender_val, np.ndarray) and gender_val.dtype.char == 'U':
                        # Unicode string array
                        motion['gender'] = str(gender_val.flat[0])
                    else:
                        motion['gender'] = str(gender_val[0] if hasattr(gender_val, '__getitem__') else gender_val)
                else:
                    motion['gender'] = str(gender_val) if gender_val is not None else 'neutral'
                # Normalize gender value
                gender_str = motion['gender'].lower().strip()
                if gender_str in ['female', 'f']:
                    motion['gender'] = 'female'
                elif gender_str in ['male', 'm']:
                    motion['gender'] = 'male'
                else:
                    motion['gender'] = 'neutral'
            except Exception as e:
                print(f"Warning: Could not extract gender from {filepath}: {e}")
                motion['gender'] = 'neutral'
        else:
            # For SMAL, gender is not applicable
            motion['gender'] = 'neutral' if model_type == 'smplx' else 'animal'
        
        if 'fps' in data:
            fps_val = data['fps']
            try:
                if isinstance(fps_val, (list, np.ndarray)):
                    if fps_val.size > 0:
                        motion['fps'] = float(fps_val.flat[0] if hasattr(fps_val, 'flat') else fps_val[0])
                    else:
                        motion['fps'] = 120.0
                else:
                    motion['fps'] = float(fps_val) if fps_val is not None else 120.0
            except:
                motion['fps'] = 120.0
        else:
            motion['fps'] = 120.0
        
        # Metadata
        if 'metadata' in data:
            try:
                motion['metadata'] = {k: v[0] if len(v) > 0 else '' 
                                     for k, v in data['metadata'][0][0].items()}
            except:
                motion['metadata'] = {'filename': os.path.basename(filepath)}
        else:
            motion['metadata'] = {'filename': os.path.basename(filepath)}
        
        # Validate shapes based on model type
        N = motion['poses'].shape[0]
        expected_pose_dims = num_joints * 3
        if motion['poses'].shape[1] != expected_pose_dims:
            print(f"Warning: Unexpected poses shape {motion['poses'].shape}, expected [N, {expected_pose_dims}] for {model_type}")
        if motion['trans'].shape != (N, 3):
            print(f"Warning: Unexpected trans shape {motion['trans'].shape}, expected [{N}, 3]")
        
        # Validate betas: can be static [num_betas] or time-varying [N, num_betas]
        if motion['betas'].ndim == 1:
            # Static betas
            if motion['betas'].shape[0] != num_betas:
                print(f"Warning: Unexpected static betas shape {motion['betas'].shape}, expected [{num_betas}] for {model_type}")
        elif motion['betas'].ndim == 2:
            # Time-varying betas
            if motion['betas'].shape != (N, num_betas):
                print(f"Warning: Unexpected time-varying betas shape {motion['betas'].shape}, expected [{N}, {num_betas}] for {model_type}")
        else:
            print(f"Warning: Unexpected betas dimensions: {motion['betas'].shape}")
        
        return motion

