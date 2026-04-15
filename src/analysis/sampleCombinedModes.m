function combined_modes_SE3 = sampleCombinedModes(PCA_shape, PCA_pose, sampling_params, model_type)
% SAMPLECOMBINEDMODES Sample combined shape+pose variations from PCA
%
% This function samples variations that combine both shape (betas) and pose
% changes together, representing the true principal components of motion.
%
% Input:
%   model_type - (Optional) 'smplx' or 'smal' to preserve in output

if nargin < 4
    model_type = [];  % Will not set model_type if not provided
end

% Prepare parameters for sampleModes (expects 'range' not 'sigma_scale')
params.n_samples = sampling_params.n_samples;
params.range = sampling_params.sigma_scale;  % range is in units of std deviation

% Assign n_modes to PCA structs (required by sampleModes)
PCA_shape.n_modes = sampling_params.n_modes;
PCA_pose.n_modes = sampling_params.n_modes;

% Sample shape and pose variations separately using existing functions
shape_modes = sampleModes(PCA_shape, params);
pose_modes  = sampleModes_SE3(PCA_pose, params);

% Get n_frames
if iscell(PCA_pose.mu) && ~isempty(PCA_pose.mu)
    n_frames = size(PCA_pose.mu{1}, 3);
else
    n_frames = size(PCA_pose.mu, 3);
end

% Combine shape and pose variations
[n, m] = size(shape_modes);
combined_modes_SE3 = cell(n, m);

for i=1:n
    for j=1:m
        combined_modes_SE3{i, j}.fname = sprintf('combined_mode_%d_%d.mat', i, j);
        % Use time-varying betas from shape mode
        combined_modes_SE3{i, j}.betas = repmat(shape_modes{i, j}, 1, n_frames);  % [16 x 1] -> [16 x N]
        % Use pose trajectory from pose mode
        combined_modes_SE3{i, j}.poses = pose_modes{i, j};
        combined_modes_SE3{i, j}.timestamp = linspace(0, 1, n_frames);
        % Preserve model_type if provided
        if ~isempty(model_type)
            combined_modes_SE3{i, j}.model_type = model_type;
        end
    end
end

end

