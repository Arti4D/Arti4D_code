function smplx_struct = SE3_to_SMPLX(seq_SE3)
%
% Input  is a sequence in SE3 and outputs an SMPLX compatible repo
%
%n_frames = size(seq_SE3.betas, 2);
%n_joints = nume(seq_SE3, poses);

% Handle fname field (may not exist for animal data)
if isfield(seq_SE3, 'fname')
    smplx_struct.fname = seq_SE3.fname;
else
    smplx_struct.fname = 'unnamed_sequence';
end

% Get number of frames from poses (before processing betas)
[poses_old_format, joints_old_format, ~] = SE3Trajectory2LieAlgebraTrajectory(seq_SE3.poses);
n_frames = size(poses_old_format, 3);

% Convert betas to SMPLX format: [n_frames x num_betas]
% SE3 format: [num_betas x n_frames] or [num_betas x 1]
% Extract first frame's beta (betas should be static)
if size(seq_SE3.betas, 2) > 1
    first_frame_beta = seq_SE3.betas(:, 1);  % [num_betas x 1]
else
    first_frame_beta = seq_SE3.betas;  % [num_betas x 1]
end
smplx_struct.betas = repmat(first_frame_beta', n_frames, 1);  % [n_frames x num_betas]

smplx_struct.timestamp = seq_SE3.timestamp;

% Preserve model_type if it exists (critical for SMAL vs SMPL-X)
if isfield(seq_SE3, 'model_type')
    smplx_struct.model_type = seq_SE3.model_type;
end

% Preserve gender if it exists (critical for gender-specific SMPL-X models)
if isfield(seq_SE3, 'gender')
    smplx_struct.gender = seq_SE3.gender;
end

% Convert from old format [3 x n_joints x n_frames] to universal format [N x params]
% poses_old_format is [3 x n_joints x n_frames]
% We need [n_frames x (3*n_joints)]
n_joints = size(poses_old_format, 2);
smplx_struct.poses = reshape(permute(poses_old_format, [3, 1, 2]), n_frames, 3*n_joints);

% CRITICAL: Apply temporal smoothing to fix axis-angle discontinuities
% This is necessary after SE(3) warping/interpolation which can introduce branch cuts
smplx_struct.poses = smooth_axis_angle_sequence(smplx_struct.poses);

% joints_old_format is [3 x n_joints x n_frames]
% We need [n_frames x 3 x n_joints]
smplx_struct.joints = permute(joints_old_format, [3, 1, 2]);

%% The global translation vector
if isfield(seq_SE3, 'trans')
    smplx_struct.trans = seq_SE3.trans;
else
    % Let's assign to it the location of the root joint
    % joints is now [n_frames x 3 x n_joints], so root joint is [:, :, 1]
    smplx_struct.trans = squeeze(smplx_struct.joints(:, :, 1));   
    % Subtract root joint position from all joints
    for i=1:size(smplx_struct.joints, 3)
        smplx_struct.joints(:, :, i) = smplx_struct.joints(:, :, i) - smplx_struct.trans;
    end
end