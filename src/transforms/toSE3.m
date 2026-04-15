function data_SE3 = toSE3(data)
%
% Converts the SMPL(X) data into SE3
%
% It also adds the global translation to the location of the joints
%
% SMPL-X joints:
% - Each joint has a relative rotation (expressed in axis-angle rodrigues)
% and 3D position (translation)
%
% This function converts this representation to 4x4 matric (rotation matrix +
% translation vector). Still, the rotations are represented in relative
% rotations (i.e., each joint relative to its parent joint as is in SMPL
% and SMPL-X) - should not be converted to global rotations
%

params.doTranslation = 0;
params.doRotation    = 0;

n_surfaces = numel(data);

for i=1:n_surfaces
    data_SE3{i}.fname = data{i}.fname;
    
    % Convert betas to SE3 format: [num_betas x n_frames]
    % Handle both formats: [n_frames x num_betas] (SMPLX) or [num_betas x n_frames] (SE3)
    beta_size = size(data{i}.betas);
    if beta_size(1) > beta_size(2) && beta_size(2) >= 10 && beta_size(2) <= 50
        % SMPLX format: [n_frames x num_betas] -> transpose to [num_betas x n_frames]
        data_SE3{i}.betas = data{i}.betas';
    else
        % Already in SE3 format: [num_betas x n_frames] or [num_betas x 1]
        data_SE3{i}.betas = data{i}.betas;
    end
    
    % Preserve model_type if it exists (critical for SMAL vs SMPL-X)
    if isfield(data{i}, 'model_type')
        data_SE3{i}.model_type = data{i}.model_type;
    end
    
    % Preserve gender if it exists (critical for gender-specific SMPL-X models)
    if isfield(data{i}, 'gender')
        data_SE3{i}.gender = data{i}.gender;
    end
    
    % Let's first add global trans to the joint locations  - yes, needed to
    % get propoer animation (since we are dealing with a sequence)
    joints = data{i}.joints;
    
    for j =1: size(joints, 2)   % no. of coordinates (3: X, Y, Z)
        joints(:, j, :) = squeeze(joints(:, j, :)) + data{i}.trans(:, j);        
    end    
    
    %% Now each joint will be represented with a 6D columnvector 
    %  The first 3D correspond to axis-angle rotations, the last 3 are the
    %  global position ofthe joint
    %  H is now of shape 6 x njoints x T
    
    % Reshape poses from (frames, 165) to (3, n_joints, frames) for concatenation
    n_frames = size(data{i}.poses, 1);
    n_params = size(data{i}.poses, 2);
    n_joints = n_params / 3;  % 165/3 = 55 joints
    poses_reshaped = reshape(data{i}.poses', 3, n_joints, n_frames);
    
    % Transpose joints from (frames, 3, n_joints) to (3, n_joints, frames)
    joints_transposed = permute(joints, [2, 3, 1]);  % (3, n_joints, frames)
    
    H = [poses_reshaped; joints_transposed];  % Concatenate (3,n_joints,T) + (3,n_joints,T) = (6,n_joints,T)   

    %% Let's convert to SE3 - 
    %  The output is 4x4 matrix per joint
    %  poses is cell{1, njoints}
    %  each cell, i.e., poses{i} is of size 4 x 4 x T
    data_SE3{i}.poses = sequence_lie_algebra_to_se3(H);  
    
    %% Let's ensure that the poses are rotation matrices
    for j =1: size(joints, 2)
       for k=1:size(data_SE3{i}.poses{j}, 3 )  
           R = squeeze(data_SE3{i}.poses{j}(1:3, 1:3, k));
        
            [U, S, V] = svd(R);
            newR = U * V';
            data_SE3{i}.poses{j}(1:3, 1:3, k) = newR;
       end
       
    end

    data_SE3{i}.timestamp = data{i}.timestamp;    
end