#!/usr/bin/env python3
"""
Motion Processor Module

Handles direct processing of motion sequences for visualization.
"""

import os
from pathlib import Path
from .motion_loader import MotionLoader
from .motion_renderer import MotionRenderer


# Define color scheme based on motion type
COLOR_SCHEME = {
    'raw': [0.5, 0.7, 0.9],        # Light blue for raw/original motions
    'original': [0.5, 0.7, 0.9],   # Light blue for original motions
    'source': [0.2, 0.5, 0.9],     # Bright blue for source motions
    'before': [0.9, 0.5, 0.2],     # Orange for before alignment
    'target': [0.9, 0.5, 0.2],     # Orange for target motions
    'warped': [0.9, 0.6, 0.3],     # Orange for warped/resampled motions
    'resampled': [0.9, 0.6, 0.3],  # Orange for resampled motions
    'aligned': [0.2, 0.8, 0.4],    # Green for aligned motions
    'after': [0.2, 0.8, 0.4],      # Green for after alignment
    'mean': [0.7, 0.4, 0.8],       # Purple for mean/PCA motions
    'pca': [0.7, 0.4, 0.8],        # Purple for PCA motions
    'realigned': [0.4, 0.8, 0.5],  # Green for realigned motions
    'synth': [0.9, 0.7, 0.3],      # Yellow for synthesized motions
    'synthesis': [0.9, 0.7, 0.3],  # Yellow for synthesized motions
}


def assign_color_from_label(label):
    """
    Automatically assign color based on label keywords
    
    Args:
        label: Motion label string
        
    Returns:
        RGB color list or None if no match
    """
    label_lower = label.lower()
    
    # Check keywords in priority order
    if 'source' in label_lower or 'sourcemotion' in label_lower or 'crosssource' in label_lower:
        return COLOR_SCHEME['source']
    elif 'before' in label_lower or ('target' in label_lower and 'after' not in label_lower and 'aligned' not in label_lower) or 'targetbefore' in label_lower:
        return COLOR_SCHEME['before']
    elif 'after' in label_lower or 'aligned' in label_lower or 're-aligned' in label_lower or 'realigned' in label_lower or 'targetafter' in label_lower:
        return COLOR_SCHEME['aligned']
    elif 'mean' in label_lower or ('pca' in label_lower and 'mean' in label_lower) or 'crossmean' in label_lower:
        return COLOR_SCHEME['mean']
    elif 'cross' in label_lower and 'target' in label_lower:
        return COLOR_SCHEME['before']  # Cross-action target uses orange
    elif 'pca' in label_lower:
        return COLOR_SCHEME['mean']  # PCA modes use purple
    elif 'synth' in label_lower or 'synthesis' in label_lower:
        return COLOR_SCHEME['synth']
    elif 'warped' in label_lower or 'resampled' in label_lower:
        # Vary orange intensity based on warp strength
        if '0.6' in label_lower or '0.5' in label_lower:
            return [0.9, 0.4, 0.1]  # Darker orange for high warp
        elif '0.4' in label_lower:
            return [0.9, 0.5, 0.2]  # Medium orange
        else:
            return [0.9, 0.6, 0.3]  # Light orange
    elif 'raw' in label_lower or 'original' in label_lower:
        return COLOR_SCHEME['raw']
    
    return None  # No automatic color


def process_direct_motions(motion_paths, output_path, labels=None, fields=None, layout='horizontal',
                          spacing=1.2, fps=15, skip_rate=2, title=None, project_root=None):
    """
    Process motions directly from file paths (called from MATLAB)
    
    Args:
        motion_paths: List of motion file paths (.mat or .npz)
        output_path: Output GIF path
        labels: List of labels for color assignment (optional)
        fields: List of field names to extract from .mat files (optional)
        layout: Layout style ('horizontal' or 'grid')
        spacing: Spacing between motions
        fps: Frames per second
        skip_rate: Render every Nth frame
        title: Title for console output (optional)
        project_root: Project root directory (optional)
        
    Returns:
        bool: True if successful, False otherwise
    """
    
    if project_root is None:
        project_root = Path(__file__).parent.parent.parent
    
    # Load motions
    motions = []
    colors = []
    loader = MotionLoader()
    
    for i, motion_path in enumerate(motion_paths):
        # Resolve path relative to project root
        if not os.path.isabs(motion_path):
            motion_path = os.path.join(project_root, motion_path)
        
        if not os.path.exists(motion_path):
            print(f"Warning: Motion file not found: {motion_path}")
            continue
        
        # Load motion (with optional field extraction)
        field = fields[i] if fields and i < len(fields) else None
        motion = loader.load(motion_path, field=field)
        motion['label'] = labels[i] if labels and i < len(labels) else os.path.basename(motion_path)
        motions.append(motion)
        
        # Assign color
        if labels and i < len(labels):
            auto_color = assign_color_from_label(labels[i])
            if auto_color:
                colors.append(auto_color)
            else:
                colors.append([0.8, 0.8, 0.8])
        else:
            colors.append([0.8, 0.8, 0.8])
        
    
    if not motions:
        print("Error: No motions loaded!")
        return False
    
    # Setup renderer
    model_path = os.path.join(project_root, 'models/smplx')
    renderer = MotionRenderer(smplx_model_path=model_path)
    
    # Render
    if not os.path.isabs(output_path):
        output_path = os.path.join(project_root, output_path)
    
    renderer.render_to_gif(
        motions=motions,
        output_path=output_path,
        layout=layout,
        spacing=spacing,
        fps=fps,
        skip_rate=skip_rate,
        save_meshes=False,
        colors=colors if colors else None
    )
    
    return True

