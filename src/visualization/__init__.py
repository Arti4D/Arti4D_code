"""
Motion Visualization Package

Provides tools for loading and rendering motion sequences to GIF.

Usage:
    from src.visualization import MotionLoader, MotionRenderer, process_direct_motions
    
    # Load motion
    motion = MotionLoader.load('path/to/motion.mat')
    
    # Render motions
    renderer = MotionRenderer()
    renderer.render_to_gif([motion1, motion2], 'output.gif')
    
    # Or use direct processing (called from MATLAB)
    process_direct_motions(['motion1.npz', 'motion2.npz'], 'output.gif')
"""

from .motion_loader import MotionLoader
from .motion_renderer import MotionRenderer
from .motion_processor import process_direct_motions

__all__ = [
    'MotionLoader',
    'MotionRenderer',
    'process_direct_motions',
]
