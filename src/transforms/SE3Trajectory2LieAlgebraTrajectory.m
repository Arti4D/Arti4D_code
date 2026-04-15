function [pos_rots, joint_coord3d, H] = SE3Trajectory2LieAlgebraTrajectory(p)
%
% p - cell of n_joints elements. Each element is of the form 4 x 4 x
% n_frames 
%
% Returns
% pose_rots: (3 x n_joints) \times n_frames in Euler angle rep
% joint_coord3d: 3D joints in the form a cell of n_frames, each cell is of the
% form 3 x n_joints
%

n_frames = size(p{1}, 3);
n_joints = numel(p);

pos_rots       = zeros(3 ,  n_joints, n_frames);
joint_coord3d  = zeros(3 ,  n_joints, n_frames); % cell(1, n_frames);
H              = zeros(6 ,  n_joints, n_frames); % cell(1, n_frames); 

for i=1:n_joints, 
  
    joints = p{i}; % of type 4 x 4 x n_frames
    %h = se3tolie_algebra(joints);
    
    prev_axis_angle = []; % Track previous axis-angle for continuity
    
    for t=1:n_frames,
        v = squeeze(joints(:,:, t));
        
        % Extract rotation and translation
        R = v(1:3, 1:3);
        trans = v(1:3, 4);
        
        % Use stable axis-angle converter with temporal continuity
        axis_angle = rotmat2axisangle_stable(R, prev_axis_angle);
        prev_axis_angle = axis_angle; % Update for next frame
        
        pos_rots(:, i, t)      = axis_angle; 
        joint_coord3d(:, i, t) = trans;
        H(:, i, t)  = [axis_angle; trans];
    end       
  
end

