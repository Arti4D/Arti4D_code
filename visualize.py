#!/usr/bin/env python3
"""
Motion Visualization CLI

Called directly from MATLAB to render motion sequences to GIF.

Usage (from MATLAB):
    visualize_motions(motion_paths, output_path, 'Labels', labels, ...)

Direct Python usage:
    python visualize.py \
        --motions motion1.npz motion2.npz \
        --labels raw raw \
        --output output.gif \
        --title "My Visualization"

Examples:
    # Visualize raw motions
    python visualize.py --motions data/50004.npz data/50007.npz \
        --labels raw raw --output raw.gif
    
    # With field extraction from .mat files
    python visualize.py --motions test.mat test.mat \
        --fields source target_warped \
        --labels original warped --output comparison.gif

For more information, see README.md
"""

import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.visualization import process_direct_motions


def main():
    """Main entry point for visualization CLI"""
    
    parser = argparse.ArgumentParser(
        description="Motion visualization - renders motion sequences to GIF",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --motions motion1.npz motion2.npz --labels raw raw --output output.gif
  %(prog)s --motions test.mat --fields source --output source.gif
  
For more information, see README.md
        """
    )
    
    parser.add_argument(
        '--motions',
        nargs='+',
        required=True,
        help="List of motion file paths (.mat or .npz)"
    )
    
    parser.add_argument(
        '--output',
        required=True,
        help="Output GIF path"
    )
    
    parser.add_argument(
        '--labels',
        nargs='+',
        help="List of labels for each motion (for color assignment)"
    )
    
    parser.add_argument(
        '--layout',
        default='horizontal',
        choices=['horizontal', 'grid'],
        help="Layout style (default: horizontal)"
    )
    
    parser.add_argument(
        '--spacing',
        type=float,
        default=1.0,
        help="Spacing between motions (default: 1.2)"
    )
    
    parser.add_argument(
        '--fps',
        type=int,
        default=30,
        help="Frames per second (default: 15)"
    )
    
    parser.add_argument(
        '--skip-rate',
        type=int,
        default=1,
        help="Render every Nth frame (default: 2)"
    )
    
    parser.add_argument(
        '--title',
        help="Visualization title (for console output)"
    )
    
    parser.add_argument(
        '--fields',
        nargs='+',
        help="Field names to extract from .mat files (one per motion file)"
    )
    
    parser.add_argument(
        '--project-root',
        help="Project root directory (default: auto-detect from script location)"
    )
    
    args = parser.parse_args()
    
    # Validate
    if args.labels and len(args.labels) != len(args.motions):
        parser.error(f"Number of labels ({len(args.labels)}) must match number of motions ({len(args.motions)})")
    
    if args.fields and len(args.fields) != len(args.motions):
        parser.error(f"Number of fields ({len(args.fields)}) must match number of motions ({len(args.motions)})")
    
    # Determine project root
    if args.project_root:
        project_root = Path(args.project_root).resolve()
    else:
        project_root = Path(__file__).parent.resolve()
    
    # Process motions
    success = process_direct_motions(
        motion_paths=args.motions,
        output_path=args.output,
        labels=args.labels,
        fields=args.fields,
        layout=args.layout,
        spacing=args.spacing,
        fps=args.fps,
        skip_rate=args.skip_rate,
        title=args.title,
        project_root=project_root
    )
    
    return 0 if success else 1


if __name__ == '__main__':
    sys.exit(main())

