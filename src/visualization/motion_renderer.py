import numpy as np
import open3d as o3d
import torch
import os
from smplx import SMPLX
from tqdm import tqdm
from PIL import Image
from multiprocessing import Pool, cpu_count
import functools

# Import SMAL model
try:
    from .smal_model import create_smal_model
    SMAL_AVAILABLE = True
except ImportError:
    SMAL_AVAILABLE = False
    print("Warning: SMAL model not available")


def _render_single_motion_worker(task_args, smplx_model_path, skip_rate, width, height, desired_human_height_pixels):
    """
    Worker function for parallel motion rendering
    This function is called in a separate process for each motion
    
    Args:
        task_args: Tuple of (motion_idx, total_motions, motion, color)
        smplx_model_path: Path to SMPL-X models
        skip_rate: Render every Nth frame
        width: Render width
        height: Render height
        desired_human_height_pixels: Target human height in pixels
        
    Returns:
        List of rendered frames for this motion
    """
    motion_idx, total_motions, motion, color = task_args
    
    # Create a new renderer instance for this process
    renderer = MotionRenderer(smplx_model_path)
    
    color_info = f" (color: {color})" if color else ""
    
    # Render frames for this motion
    frames = renderer.render_motion_frames(
        motion,
        num_frames=None,
        skip_rate=skip_rate,
        width=width,
        height=height,
        desired_human_height_pixels=desired_human_height_pixels,
        color=color
    )
    
    
    return frames


class MotionRenderer:
    def __init__(self, smplx_model_path, smal_model_path=None):
        """
        Initialize renderer with support for both SMPL-X and SMAL models
        
        Args:
            smplx_model_path: Path to SMPL-X models directory
            smal_model_path: Path to SMAL model .pkl file (optional)
        """
        self.smplx_model_path = smplx_model_path
        self.smal_model_path = smal_model_path or os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 
                                                                 'models', 'smal', 'my_smpl_00781_4_all.pkl')
        self.smplx_models = {}  # Cache for different genders
        self.smal_model = None  # Cache for SMAL model
    
    def get_smplx_model(self, gender):
        """Get or create SMPL-X model for a specific gender"""
        if gender not in self.smplx_models:
            self.smplx_models[gender] = SMPLX(
                model_path=self.smplx_model_path,
                gender=gender,
                use_pca=False,
                num_betas=16,
                batch_size=1
            )
        return self.smplx_models[gender]
    
    def get_smal_model(self):
        """Get or create SMAL model"""
        if self.smal_model is None:
            import pickle
            import sys
            import os
            # Try relative import first, then absolute import
            try:
                from .smal_warapper import SMALLayer
            except ImportError:
                # Fallback to absolute import
                smal_wrapper_path = os.path.join(os.path.dirname(__file__), 'smal_warapper.py')
                if os.path.exists(smal_wrapper_path):
                    import importlib.util
                    spec = importlib.util.spec_from_file_location("smal_warapper", smal_wrapper_path)
                    smal_module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(smal_module)
                    SMALLayer = smal_module.SMALLayer
                else:
                    raise ImportError(f"Could not find smal_warapper.py at {smal_wrapper_path}")
            
            if not os.path.exists(self.smal_model_path):
                raise FileNotFoundError(f"SMAL model file not found: {self.smal_model_path}")
            
            # Load SMAL model data
            # Try to import chumpy, but handle gracefully if not available
            try:
                import chumpy as ch
            except ImportError:
                # If chumpy is not available, try to load without it
                # This may fail if the pickle file contains chumpy objects
                pass
            
            with open(self.smal_model_path, 'rb') as f:
                try:
                    smal_data = pickle.load(f, encoding="latin1")
                except (ModuleNotFoundError, AttributeError) as e:
                    if 'chumpy' in str(e).lower():
                        raise ImportError(
                            "chumpy module is required to load SMAL model. "
                            "Please install it: pip install chumpy"
                        ) from e
                    raise
            
            # Create SMAL layer (AniMer implementation)
            self.smal_model = SMALLayer(num_betas=41, **smal_data)
            
        return self.smal_model
    
    def create_mesh(self, motion, frame_idx, color=None, highlight_joint=None, highlight_color=None):
        """Create mesh for a specific frame with optional color and joint highlighting"""
        poses = motion['poses']
        betas = motion['betas']
        model_type = motion.get('model_type', 'smplx')  # Default to SMPL-X
        gender = motion.get('gender', 'neutral')
        
        # Choose model based on type
        if model_type == 'smal':
            return self._create_smal_mesh(motion, frame_idx, color, highlight_joint, highlight_color)
        else:
            return self._create_smplx_mesh(motion, frame_idx, color, highlight_joint, highlight_color)
    
    def _create_smplx_mesh(self, motion, frame_idx, color=None, highlight_joint=None, highlight_color=None):
        """Create SMPL-X mesh for a specific frame with optional joint highlighting"""
        poses = motion['poses']
        betas = motion['betas']
        gender = motion.get('gender', 'neutral')
        
        # Get model
        model = self.get_smplx_model(gender)
        
        # Extract pose for this frame
        if len(poses.shape) == 2:
            pose_frame = torch.tensor(poses[frame_idx:frame_idx+1, :], dtype=torch.float32)
        else:
            pose_frame = torch.tensor(poses[frame_idx, :], dtype=torch.float32).unsqueeze(0)
        
        # Extract betas for this frame - handle various shapes
        if len(betas.shape) == 2:  # Time-varying betas [N x 16]
            beta_frame = torch.tensor(betas[frame_idx, :], dtype=torch.float32).unsqueeze(0)
        else:  # Static betas [16]
            beta_frame = torch.tensor(betas[:16], dtype=torch.float32).unsqueeze(0)
        
        # Ensure beta_frame is [1, 16]
        if beta_frame.shape[1] != 16:
            if beta_frame.shape[1] > 16:
                beta_frame = beta_frame[:, :16]
            else:
                padding = torch.zeros((1, 16 - beta_frame.shape[1]), dtype=torch.float32)
                beta_frame = torch.cat([beta_frame, padding], dim=1)
        
        # Zero translation and orientation for centered rendering
        trans_zero = torch.zeros((1, 3), dtype=torch.float32)
        global_orient = torch.zeros((1, 3), dtype=torch.float32)
        
        # Forward pass - request joints if highlighting is needed
        return_joints = highlight_joint is not None
        output = model(
            body_pose=pose_frame[:, 3:66],
            global_orient=global_orient,
            transl=trans_zero,
            betas=beta_frame,
            return_verts=True,
            return_joints=return_joints
        )
        
        # Create Open3D mesh
        vertices = output.vertices[0].detach().cpu().numpy()
        faces = model.faces
        
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(vertices)
        mesh.triangles = o3d.utility.Vector3iVector(faces)
        
        # Rotate 30 degrees around Y-axis for better viewing angle
        R = mesh.get_rotation_matrix_from_xyz((0, np.radians(30), 0))
        mesh.rotate(R, center=(0, 0, 0))
        
        mesh.compute_vertex_normals()
        
        # Apply joint highlighting if specified
        if highlight_joint is not None and return_joints:
            joints = output.joints[0].detach().cpu().numpy()  # [num_joints, 3]
            
            # Ensure joint index is valid
            if 0 <= highlight_joint < joints.shape[0]:
                joint_pos = joints[highlight_joint]  # [3]
                
                # Apply rotation to joint position (same as mesh)
                joint_pos_rotated = (R @ joint_pos.reshape(3, 1)).flatten()
                
                # Default highlight color is bright red
                if highlight_color is None:
                    highlight_color = [1.0, 0.0, 0.0]  # Bright red
                elif isinstance(highlight_color, str):
                    highlight_color = self._color_name_to_rgb(highlight_color)
                    highlight_color = [c / 255.0 if c > 1.0 else c for c in highlight_color]
                else:
                    highlight_color = [c / 255.0 if c > 1.0 else c for c in highlight_color]
                
                # Find vertices near the joint (within a threshold distance)
                vertices_array = np.asarray(mesh.vertices)
                distances = np.linalg.norm(vertices_array - joint_pos_rotated, axis=1)
                
                # Use adaptive threshold: 5% of mesh bounding box diagonal
                bbox = mesh.get_axis_aligned_bounding_box()
                bbox_size = np.linalg.norm(bbox.get_max_bound() - bbox.get_min_bound())
                threshold = 0.05 * bbox_size
                
                # Create vertex colors (default to mesh color or white)
                vertex_colors = np.ones((len(vertices_array), 3))
                if color is not None:
                    if isinstance(color, str):
                        base_color = self._color_name_to_rgb(color)
                    else:
                        base_color = color
                    base_color_normalized = [c / 255.0 if c > 1.0 else c for c in base_color]
                    vertex_colors[:] = base_color_normalized
                else:
                    vertex_colors[:] = [0.7, 0.7, 0.7]  # Default gray
                
                # Highlight vertices near the joint
                highlight_mask = distances < threshold
                vertex_colors[highlight_mask] = highlight_color
                
                mesh.vertex_colors = o3d.utility.Vector3dVector(vertex_colors)
            else:
                # Invalid joint index, just apply uniform color
                if color is not None:
                    if isinstance(color, str):
                        color = self._color_name_to_rgb(color)
                    color_normalized = [c / 255.0 if c > 1.0 else c for c in color]
                    mesh.paint_uniform_color(color_normalized)
        else:
            # No highlighting, apply uniform color if specified
            if color is not None:
                if isinstance(color, str):
                    color = self._color_name_to_rgb(color)
                color_normalized = [c / 255.0 if c > 1.0 else c for c in color]
                mesh.paint_uniform_color(color_normalized)
        
        return mesh
    
    def _create_smal_mesh(self, motion, frame_idx, color=None, highlight_joint=None, highlight_color=None):
        """Create SMAL mesh for a specific frame"""
        import torch
        from scipy.spatial.transform import Rotation as R
        
        poses = motion['poses']  # [N, 105] in axis-angle format
        betas = motion['betas']  # [N, 41] or [41]
        
        # Get model
        model = self.get_smal_model()
        
        # Extract pose for this frame (axis-angle format)
        if len(poses.shape) == 2:
            pose_frame_aa = poses[frame_idx, :]  # [105]
        else:
            pose_frame_aa = poses[frame_idx, :]
        
        # Extract betas for this frame
        if len(betas.shape) == 2:  # Time-varying betas [N x 41]
            beta_frame = torch.tensor(betas[frame_idx, :], dtype=torch.float32).unsqueeze(0)
        else:  # Static betas [41]
            beta_frame = torch.tensor(betas, dtype=torch.float32).unsqueeze(0)
        
        # Ensure beta_frame is [1, 41]
        if beta_frame.shape[1] != 41:
            if beta_frame.shape[1] > 41:
                beta_frame = beta_frame[:, :41]
            else:
                padding = torch.zeros((1, 41 - beta_frame.shape[1]), dtype=torch.float32)
                beta_frame = torch.cat([beta_frame, padding], dim=1)
        
        # Convert axis-angle to rotation matrices (AniMer SMAL expects rotation matrices)
        # Split pose into global_orient and body_pose
        global_orient_aa = pose_frame_aa[:3]  # (3,)
        body_pose_aa = pose_frame_aa[3:]      # (102,)
        
        # IMPORTANT: Zero out global orientation for centered visualization
        # (Similar to what we do for SMPL-X humans)
        global_orient_tensor = torch.eye(3, dtype=torch.float32).unsqueeze(0).unsqueeze(0)  # Identity rotation
        
        # Body pose: (102,) -> (34, 3) -> (34, 3, 3) -> (1, 34, 3, 3)
        body_pose_aa_reshaped = body_pose_aa.reshape(34, 3)
        body_pose_rotmat = R.from_rotvec(body_pose_aa_reshaped).as_matrix()
        body_pose_tensor = torch.from_numpy(body_pose_rotmat).float().unsqueeze(0)
        
        # Forward pass with rotation matrices
        # SMAL models may not support return_joints, so we'll handle it gracefully
        try:
            output = model(
                betas=beta_frame,
                global_orient=global_orient_tensor,
                pose=body_pose_tensor,
                transl=None,  # Zero translation
                return_verts=True,
                return_joints=(highlight_joint is not None)
            )
        except TypeError:
            # Model doesn't support return_joints parameter
            output = model(
                betas=beta_frame,
                global_orient=global_orient_tensor,
                pose=body_pose_tensor,
                transl=None,
                return_verts=True
            )
            if highlight_joint is not None:
                highlight_joint = None  # Disable highlighting if not supported
        
        # Create Open3D mesh
        vertices = output.vertices[0].detach().cpu().numpy()
        faces = model.faces.cpu().numpy()
        
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(vertices)
        mesh.triangles = o3d.utility.Vector3iVector(faces)
        
        # Rotate mesh for better viewing angle
        # Rotate -90 degrees around X-axis for animals (no Y-axis rotation)
        rotation_matrix = mesh.get_rotation_matrix_from_xyz((-np.pi/2, 0, 0))
        mesh.rotate(rotation_matrix, center=(0, 0, 0))
        
        mesh.compute_vertex_normals()
        
        # Apply joint highlighting if specified and joints are available
        if highlight_joint is not None and hasattr(output, 'joints'):
            joints = output.joints[0].detach().cpu().numpy()  # [num_joints, 3]
            
            # Ensure joint index is valid
            if 0 <= highlight_joint < joints.shape[0]:
                joint_pos = joints[highlight_joint]  # [3]
                
                # Apply rotation to joint position (same as mesh)
                joint_pos_rotated = (rotation_matrix @ joint_pos.reshape(3, 1)).flatten()
                
                # Default highlight color is bright red
                if highlight_color is None:
                    highlight_color = [1.0, 0.0, 0.0]  # Bright red
                elif isinstance(highlight_color, str):
                    highlight_color = self._color_name_to_rgb(highlight_color)
                    highlight_color = [c / 255.0 if c > 1.0 else c for c in highlight_color]
                else:
                    highlight_color = [c / 255.0 if c > 1.0 else c for c in highlight_color]
                
                # Find vertices near the joint (within a threshold distance)
                vertices_array = np.asarray(mesh.vertices)
                distances = np.linalg.norm(vertices_array - joint_pos_rotated, axis=1)
                
                # Use adaptive threshold: 5% of mesh bounding box diagonal
                bbox = mesh.get_axis_aligned_bounding_box()
                bbox_size = np.linalg.norm(bbox.get_max_bound() - bbox.get_min_bound())
                threshold = 0.05 * bbox_size
                
                # Create vertex colors (default to mesh color)
                vertex_colors = np.ones((len(vertices_array), 3))
                if color is not None:
                    if isinstance(color, str):
                        base_color = self._color_name_to_rgb(color)
                    else:
                        base_color = color
                    base_color_normalized = [c / 255.0 if c > 1.0 else c for c in base_color]
                    vertex_colors[:] = base_color_normalized
                else:
                    vertex_colors[:] = [0.7, 0.5, 0.3]  # Default brownish color for animals
                
                # Highlight vertices near the joint
                highlight_mask = distances < threshold
                vertex_colors[highlight_mask] = highlight_color
                
                mesh.vertex_colors = o3d.utility.Vector3dVector(vertex_colors)
            else:
                # Invalid joint index, just apply uniform color
                if color is not None:
                    if isinstance(color, str):
                        color = self._color_name_to_rgb(color)
                    color_normalized = [c / 255.0 if c > 1.0 else c for c in color]
                    mesh.paint_uniform_color(color_normalized)
                else:
                    mesh.paint_uniform_color([0.7, 0.5, 0.3])
        else:
            # No highlighting, apply uniform color if specified
            if color is not None:
                if isinstance(color, str):
                    color = self._color_name_to_rgb(color)
                color_normalized = [c / 255.0 if c > 1.0 else c for c in color]
                mesh.paint_uniform_color(color_normalized)
            else:
                # Default brownish color for animals
                mesh.paint_uniform_color([0.7, 0.5, 0.3])
        
        return mesh
    
    def _color_name_to_rgb(self, color_name):
        """Convert color name, hex, or RGB list to RGB values (0-1 range)"""
        # If it's already a list/tuple of numbers, assume it's RGB
        if isinstance(color_name, (list, tuple)) and len(color_name) >= 3:
            # Check if values are in 0-255 range or 0-1 range
            if max(color_name[:3]) > 1.0:
                # Convert from 0-255 to 0-1
                return [c / 255.0 for c in color_name[:3]]
            else:
                return list(color_name[:3])
        
        # If it's a string, check for hex or color name
        if isinstance(color_name, str):
            # Check for hex color (#RRGGBB)
            if color_name.startswith('#'):
                try:
                    hex_color = color_name[1:]  # Remove #
                    if len(hex_color) == 6:
                        r = int(hex_color[0:2], 16) / 255.0
                        g = int(hex_color[2:4], 16) / 255.0
                        b = int(hex_color[4:6], 16) / 255.0
                        return [r, g, b]
                except ValueError:
                    pass
            
            # Try parsing as RGB string (R,G,B)
            try:
                rgb_values = [int(x.strip()) for x in color_name.split(',')]
                if len(rgb_values) == 3:
                    # Convert from 0-255 to 0-1
                    return [c / 255.0 for c in rgb_values]
            except ValueError:
                pass
            
            # Use as color name
            color_map = {
                'red': [0.8, 0.2, 0.2],
                'blue': [0.2, 0.4, 0.8],
                'green': [0.2, 0.8, 0.3],
                'yellow': [0.9, 0.9, 0.2],
                'purple': [0.6, 0.2, 0.8],
                'orange': [0.9, 0.5, 0.1],
                'cyan': [0.2, 0.8, 0.8],
                'pink': [0.9, 0.4, 0.6],
                'gray': [0.5, 0.5, 0.5],
                'white': [0.9, 0.9, 0.9],
                'brown': [0.6, 0.4, 0.2],
                'lime': [0.5, 0.9, 0.2],
            }
            return color_map.get(color_name.lower(), [0.7, 0.7, 0.7])  # Default gray
        
        # Default gray
        return [0.7, 0.7, 0.7]
    
    def _draw_joint_marker(self, image, motion, frame_idx, joint_idx, highlight_color, camera_params, width, height):
        """
        Draw a red dot marker on the rendered image at the joint position
        
        Args:
            image: Rendered image as numpy array (H, W, 3) uint8
            motion: Motion dictionary
            frame_idx: Frame index
            joint_idx: Joint index to highlight
            highlight_color: Color for the marker (default: red)
            camera_params: Open3D camera parameters
            width: Image width
            height: Image height
            
        Returns:
            Image with joint marker drawn
        """
        try:
            from PIL import Image, ImageDraw
            
            # Get joint position from model
            model_type = motion.get('model_type', 'smplx')
            if model_type == 'smplx':
                model = self.get_smplx_model(motion.get('gender', 'neutral'))
                
                # Extract pose and betas for this frame
                poses = motion['poses']
                betas = motion['betas']
                
                if len(poses.shape) == 2:
                    pose_frame = torch.tensor(poses[frame_idx:frame_idx+1, :], dtype=torch.float32)
                else:
                    pose_frame = torch.tensor(poses[frame_idx, :], dtype=torch.float32).unsqueeze(0)
                
                if len(betas.shape) == 2:
                    beta_frame = torch.tensor(betas[frame_idx, :], dtype=torch.float32).unsqueeze(0)
                else:
                    beta_frame = torch.tensor(betas[:16], dtype=torch.float32).unsqueeze(0)
                
                if beta_frame.shape[1] != 16:
                    if beta_frame.shape[1] > 16:
                        beta_frame = beta_frame[:, :16]
                    else:
                        padding = torch.zeros((1, 16 - beta_frame.shape[1]), dtype=torch.float32)
                        beta_frame = torch.cat([beta_frame, padding], dim=1)
                
                trans_zero = torch.zeros((1, 3), dtype=torch.float32)
                global_orient = torch.zeros((1, 3), dtype=torch.float32)
                
                # Forward pass to get joints
                output = model(
                    body_pose=pose_frame[:, 3:66],
                    global_orient=global_orient,
                    transl=trans_zero,
                    betas=beta_frame,
                    return_verts=False,
                    return_joints=True
                )
                
                if hasattr(output, 'joints') and output.joints is not None:
                    joints = output.joints[0].detach().cpu().numpy()  # [num_joints, 3]
                    
                    if 0 <= joint_idx < joints.shape[0]:
                        joint_pos_3d = joints[joint_idx]  # [3]
                        
                        # Project 3D point to 2D using camera parameters
                        intrinsic = camera_params.intrinsic.intrinsic_matrix
                        extrinsic = camera_params.extrinsic
                        
                        # Convert 3D point to homogeneous coordinates
                        point_3d_homo = np.append(joint_pos_3d, 1.0)
                        
                        # Transform to camera coordinates
                        point_cam = extrinsic @ point_3d_homo
                        
                        # Project to image plane (only if point is in front of camera)
                        if point_cam[2] > 0:  # z > 0 means in front of camera
                            point_2d_homo = intrinsic @ point_cam[:3]
                            point_2d = point_2d_homo[:2] / point_2d_homo[2]
                            
                            # Convert to image coordinates (Open3D uses (0,0) at top-left)
                            x = int(point_2d[0])
                            y = int(point_2d[1])
                            
                            # Check if point is within image bounds
                            if 0 <= x < width and 0 <= y < height:
                                # Convert image to PIL Image for drawing
                                pil_image = Image.fromarray(image)
                                draw = ImageDraw.Draw(pil_image)
                                
                                # Determine marker color - ensure it's always bright red
                                if highlight_color is None:
                                    marker_color = (255, 0, 0)  # Bright red
                                elif isinstance(highlight_color, str):
                                    color_rgb = self._color_name_to_rgb(highlight_color)
                                    # Convert to 0-255 range if needed
                                    if max(color_rgb) <= 1.0:
                                        marker_color = tuple(int(c * 255) for c in color_rgb[:3])
                                    else:
                                        marker_color = tuple(int(c) for c in color_rgb[:3])
                                else:
                                    # Already a list/tuple
                                    if max(highlight_color) <= 1.0:
                                        marker_color = tuple(int(c * 255) for c in highlight_color[:3])
                                    else:
                                        marker_color = tuple(int(c) for c in highlight_color[:3])
                                
                                if highlight_color == 'red' or highlight_color is None:
                                    marker_color = (255, 0, 0)  # Force bright red
                                
                                # Draw a filled circle (dot) at the joint position
                                radius = max(3, int(min(width, height) / 100))  # Adaptive radius
                                draw.ellipse([x - radius, y - radius, x + radius, y + radius], 
                                           fill=marker_color, outline=marker_color)
                                
                                # Convert back to numpy array
                                image = np.array(pil_image)
        except Exception as e:
            # If anything fails, just return the original image
            print(f"Warning: Could not draw joint marker: {e}")
            pass
        
        return image
    
    def _make_background_transparent(self, image_rgb, threshold=240):
        """
        Convert white background to transparent
        
        Args:
            image_rgb: RGB image as numpy array (H, W, 3)
            threshold: Pixel values above this (in all channels) become transparent
            
        Returns:
            RGBA image as numpy array (H, W, 4)
        """
        # Create alpha channel
        # Pixels where all RGB values are above threshold become transparent
        mask = np.all(image_rgb >= threshold, axis=2)
        alpha = np.where(mask, 0, 255).astype(np.uint8)
        
        # Combine RGB with alpha channel
        image_rgba = np.dstack((image_rgb, alpha))
        return image_rgba
    
    def render_motion_frames(self, motion, num_frames=None, skip_rate=1, width=600, height=1080, 
                            desired_human_height_pixels=1000, color=None, transparent_bg=False,
                            highlight_joint=None, highlight_color=None):
        """
        Render individual frames of a single motion without saving
        
        Args:
            motion: Motion dictionary with poses, betas, gender
            num_frames: Number of frames to render (None = all frames)
            skip_rate: Render every Nth frame
            width: Render width in pixels
            height: Render height in pixels
            desired_human_height_pixels: Target height for human in pixels (controls camera distance)
            color: Color for the mesh (name string, RGB list, or None for default)
            transparent_bg: If True, make white background transparent (RGBA output)
            
        Returns:
            List of rendered frame images (numpy arrays in RGB or RGBA format)
        """
        total_frames = motion['poses'].shape[0]
        if num_frames is None:
            num_frames = total_frames
        else:
            num_frames = min(num_frames, total_frames)
        
        # Setup visualizer with fixed settings for this motion
        vis = o3d.visualization.Visualizer()
        vis.create_window(visible=False, width=width, height=height)
        
        # Detect model type
        model_type = motion.get('model_type', 'smplx')
        
        # Setup camera - just basic lookat, let Open3D handle the rest
        ctr = vis.get_view_control()
        ctr.set_front([0, 0, 1])   # Look from front
        ctr.set_up([0, 1, 0])      # Y is up
        
        # Set lookat point based on model type
        if model_type == 'smal':
            ctr.set_lookat([0, 0.1, 0])  # Look at animal center (lower than human)
        else:
            ctr.set_lookat([0, 0.7, 0])  # Look at human center (lowered to move person down in frame)
        
        # Add first mesh to initialize
        mesh = self.create_mesh(motion, 0, color=color, highlight_joint=highlight_joint, highlight_color=highlight_color)
        vis.add_geometry(mesh)
        vis.poll_events()
        vis.update_renderer()
        
        # CRITICAL: Calculate and set zoom to achieve desired mesh height in pixels
        # Use a FIXED reference mesh height to ensure consistent camera distance
        # regardless of actual mesh size (which may vary in geodesics due to beta interpolation)
        
        # Fixed reference heights for consistent zoom across all frames
        if model_type == 'smal':
            reference_mesh_height_meters = 0.5  # Approximate animal height in meters
        else:
            reference_mesh_height_meters = 1.7  # Approximate human height in meters
        
        # Calculate zoom using fixed reference height
        # This ensures camera distance stays constant even if mesh size changes
        # A larger zoom value = closer camera = larger mesh
        # desired_human_height_pixels / height gives the base zoom ratio
        # We use a fixed reference height so zoom doesn't change between frames
        base_zoom = desired_human_height_pixels / height
        
        # Apply zoom - this is the ONE camera parameter that actually works in Open3D
        ctr.set_zoom(base_zoom)
        vis.poll_events()
        vis.update_renderer()
        
        # CRITICAL: Save camera parameters after zoom adjustment
        # This ensures the camera stays fixed across all frames
        camera_params = ctr.convert_to_pinhole_camera_parameters()
        
        # Render frames
        rendered_frames = []
        frames_to_render = list(range(0, num_frames, skip_rate))
        
        for frame_idx in frames_to_render:
            # Update mesh for this frame
            vis.clear_geometries()
            mesh = self.create_mesh(motion, frame_idx, color=color, highlight_joint=None, highlight_color=None)  # Don't highlight mesh vertices
            vis.add_geometry(mesh)
            
            # CRITICAL: Restore camera parameters to keep it fixed
            ctr.convert_from_pinhole_camera_parameters(camera_params, allow_arbitrary=True)
            
            vis.poll_events()
            vis.update_renderer()
            
            # Capture frame as RGB numpy array
            image = vis.capture_screen_float_buffer(False)
            image_np = np.asarray(image)
            image_np = (image_np * 255).astype(np.uint8)
            
            # Draw joint marker on image if specified
            if highlight_joint is not None:
                image_np = self._draw_joint_marker(image_np, motion, frame_idx, highlight_joint, 
                                                  highlight_color, camera_params, width, height)
            
            # Make white background transparent if requested
            if transparent_bg:
                image_np = self._make_background_transparent(image_np)
            
            rendered_frames.append(image_np)
        
        vis.destroy_window()
        return rendered_frames
    
    def compose_gif(self, motion_frame_sequences, output_path, layout='horizontal', spacing_pixels=50, 
                   fps=30, title=None):
        """
        Compose multiple motion frame sequences into a single GIF
        
        Args:
            motion_frame_sequences: List of lists of frame images (each inner list is one motion)
            output_path: Path to save the GIF
            layout: 'horizontal' or 'grid'
            spacing_pixels: Pixel spacing between motions
            fps: Frames per second
            title: Optional title (not implemented yet)
            
        Returns:
            True if successful
        """
        if not motion_frame_sequences:
            return False
        
        num_motions = len(motion_frame_sequences)
        num_frames = min(len(seq) for seq in motion_frame_sequences)
        
        if num_frames == 0:
            return False
        
        # Get dimensions from first frame of first motion
        sample_frame = motion_frame_sequences[0][0]
        motion_height, motion_width = sample_frame.shape[:2]
        
        # Calculate composite image dimensions
        if layout == 'horizontal':
            composite_width = num_motions * motion_width + (num_motions - 1) * spacing_pixels
            composite_height = motion_height
        elif layout == 'grid':
            import math
            cols = math.ceil(math.sqrt(num_motions))
            rows = math.ceil(num_motions / cols)
            composite_width = cols * motion_width + (cols - 1) * spacing_pixels
            composite_height = rows * motion_height + (rows - 1) * spacing_pixels
        else:
            raise ValueError(f"Unknown layout: {layout}")
        
        # Compose frames
        composite_frames = []
        
        for frame_idx in tqdm(range(num_frames), desc="Composing GIF"):
            # Create blank composite frame (white background)
            composite = np.ones((composite_height, composite_width, 3), dtype=np.uint8) * 255
            
            # Place each motion's frame
            for motion_idx in range(num_motions):
                frame = motion_frame_sequences[motion_idx][frame_idx]
                
                if layout == 'horizontal':
                    x_offset = motion_idx * (motion_width + spacing_pixels)
                    y_offset = 0
                elif layout == 'grid':
                    row = motion_idx // cols
                    col = motion_idx % cols
                    x_offset = col * (motion_width + spacing_pixels)
                    y_offset = row * (motion_height + spacing_pixels)
                
                # Place frame in composite
                composite[y_offset:y_offset+motion_height, x_offset:x_offset+motion_width] = frame
            
            composite_frames.append(Image.fromarray(composite))
        
        # Save as GIF
        composite_frames[0].save(
            output_path,
            save_all=True,
            append_images=composite_frames[1:],
            duration=int(1000 / fps),
            loop=0
        )
        
        return True
    
    def render_to_gif(self, motions, output_path, layout='horizontal', spacing=2.0, 
                      fps=30, skip_rate=1, save_meshes=False, width=200, height=200,
                      colors=None, title=None, use_parallel=True, num_workers=None):
        """
        High-level function to render multiple motions to a GIF (compatible with existing code)
        
        This is the main entry point that combines render_motion_frames and compose_gif
        
        Args:
            motions: List of motion dictionaries
            output_path: Path to save GIF
            layout: 'horizontal' or 'grid'
            spacing: Distance between motions in meters (converted to pixels)
            fps: Frames per second
            skip_rate: Render every Nth frame
            save_meshes: Not used (kept for compatibility)
            width: Total output width (auto-calculated, this param is for compatibility)
            height: Per-motion height in pixels
            colors: List of colors for each motion (color names, RGB lists, or None)
            title: Optional title (not implemented yet)
            use_parallel: If True, render motions in parallel (faster for multiple motions)
            num_workers: Number of parallel workers (default: cpu_count - 1)
        """
        if not motions:
            return False
        
        num_motions = len(motions)
        
        # Calculate per-motion width and height based on model type
        spacing_pixels = int(spacing * 1)  # Spacing in pixels directly
        
        # Detect model type from first motion to determine dimensions
        first_model_type = motions[0].get('model_type', 'smplx') if motions else 'smplx'
        if first_model_type == 'smal':
            # SMAL animals: 200 x 200 (square)
            motion_width = 800
            motion_height = 800
            # For animals: target 80% of viewport height (they're smaller, give them more space)
            desired_human_height_pixels = int(motion_height * 0.8)  # 160 pixels for 200px height
        else:
            # SMPL-X humans: 600 x 1200 (tall)
            motion_width = 800
            motion_height = 1200
            # For humans: target 90% of viewport height (fill most of the frame)
            desired_human_height_pixels = int(motion_height * 0.9)  # 1080 pixels for 1200px height
        
        # Auto-assign colors based on labels if colors is a list of strings
        if colors is None:
            colors = [None] * num_motions
        elif len(colors) < num_motions:
            # Extend colors list if needed
            colors = list(colors) + [None] * (num_motions - len(colors))
        
        # Convert label-based colors to actual colors
        color_assignments = []
        for i, color in enumerate(colors):
            if color is None:
                color_assignments.append(None)  # Use default
            elif isinstance(color, str):
                # Check if it's a label or a color name
                color_from_label = self._get_color_for_label(color)
                color_assignments.append(color_from_label)
            else:
                # Assume it's an RGB list
                color_assignments.append(color)
        
        # Choose parallel or sequential rendering
        if use_parallel and num_motions > 1:
            motion_frame_sequences = self._render_motions_parallel(
                motions, color_assignments, skip_rate, motion_width, 
                motion_height, desired_human_height_pixels, num_workers
            )
        else:
            motion_frame_sequences = []
            for i, motion in enumerate(motions):
                motion_color = color_assignments[i]
                color_info = f" (color: {motion_color})" if motion_color else ""
                
                frames = self.render_motion_frames(
                    motion, 
                    num_frames=None,  # Use all frames
                    skip_rate=skip_rate,
                    width=motion_width,
                    height=motion_height,
                    desired_human_height_pixels=desired_human_height_pixels,
                    color=motion_color
                )
                motion_frame_sequences.append(frames)
        
        # Compose all motions into a single GIF
        success = self.compose_gif(
            motion_frame_sequences,
            output_path,
            layout=layout,
            spacing_pixels=spacing_pixels,
            fps=fps,
            title=title
        )
        
        return success
    
    def _render_motions_parallel(self, motions, color_assignments, skip_rate, 
                                 motion_width, motion_height, desired_human_height_pixels, num_workers=None):
        """
        Render multiple motions in parallel using multiprocessing
        
        Args:
            motions: List of motion dictionaries
            color_assignments: List of colors for each motion
            skip_rate: Render every Nth frame
            motion_width: Width for each motion
            motion_height: Height for each motion
            desired_human_height_pixels: Target human height in pixels
            num_workers: Number of parallel workers
            
        Returns:
            List of frame sequences (one per motion)
        """
        if num_workers is None:
            num_workers = max(1, cpu_count() - 1)  # Leave one core free
        
        num_workers = min(num_workers, len(motions))  # Don't use more workers than motions
        
        # Create worker function with fixed parameters
        render_func = functools.partial(
            _render_single_motion_worker,
            smplx_model_path=self.smplx_model_path,
            skip_rate=skip_rate,
            width=motion_width,
            height=motion_height,
            desired_human_height_pixels=desired_human_height_pixels
        )
        
        # Prepare arguments for each motion
        tasks = [(i+1, len(motions), motion, color_assignments[i]) 
                 for i, motion in enumerate(motions)]
        
        # Use multiprocessing Pool to render in parallel
        with Pool(processes=num_workers) as pool:
            motion_frame_sequences = pool.map(render_func, tasks)
        
        return motion_frame_sequences
    
    def _get_color_for_label(self, label):
        """Map motion labels to colors"""
        label_lower = label.lower()
        
        # Define color mapping for common labels (using RGB values for better control)
        label_color_map = {
            'raw': [0.5, 0.7, 0.9],          # Light blue
            'unaligned': [0.4, 0.8, 0.5],    # Light green
            'mean': [0.7, 0.4, 0.8],         # Purple
            'aligned': [0.4, 0.8, 0.5],      # Green
            'mode_min': [0.9, 0.5, 0.5],     # Light red
            'mode_max': [0.5, 0.9, 0.5],     # Light green
            'resampled': [0.9, 0.7, 0.2],    # Orange
            'warped': [0.9, 0.7, 0.2],       # Orange
            'realigned': [0.6, 0.3, 0.8],    # Purple
        }
        
        # Check if label matches any key
        for key, color in label_color_map.items():
            if key in label_lower:
                return color
        
        # Default color if no match
        return None
