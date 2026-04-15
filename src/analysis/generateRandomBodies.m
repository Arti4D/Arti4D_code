function random_bodies = generateRandomBodies(PCA_shape, PCA_pose, params, model_type)
%
% Generates random animations from the pose and shape stat models
% The output is in SE3
%
% Input:
%   model_type - (Optional) 'smplx' or 'smal' to preserve in output
%
if nargin < 4
    model_type = [];  % Will not set model_type if not provided
end

if nargin < 3
   params.n_samples = 3; % 
   params.range = 1.0; % i.e., one standard deviation 
end

if ~isfield(params, 'range')
   params.range = 1.0; % i.e., one standard deviation 
end

if ~isfield(params, 'n_samples')
   params.n_samples = 10; % i.e., one standard deviation 
end

%% Generate n_samples shapes
n_modes = numel(PCA_shape.eigenvals);
random_bodies = cell(1, params.n_samples);

% Determine the number of actual beta parameters (should be 10 for SMAL or 16 for SMPL-X)
% Handle both formats: [num_betas x num_frames] or [num_frames x num_betas]
mu_size = size(PCA_shape.mu);

% Detect format more robustly:
% - If mu has > 50 elements in first dimension, it's likely buggy PCA (frames instead of betas)
% - Standard betas: SMAL=41, SMPL-X=16, so reasonable range is 10-50
% - If rows > columns and columns is reasonable (10-50), likely [num_frames x num_betas]
% - If rows is > 50, likely buggy PCA with frames in first dimension

if mu_size(1) > 50
    % Likely buggy PCA: mu has frames (96) instead of betas (41)
    % This means PCA was computed incorrectly - we can't fix it here, but we can detect it
    warning('PCA_shape.mu has %d elements in first dimension - likely buggy PCA (frames instead of betas). Expected ~41 for SMAL or ~16 for SMPL-X.', mu_size(1));
    % Try to infer from eigenvects if available
    if iscell(PCA_shape.eigenvects) && ~isempty(PCA_shape.eigenvects)
        eigenvect_size = size(PCA_shape.eigenvects{1});
        if eigenvect_size(1) <= 50
            % Eigenvect has correct dimension - use it
            n_betas = eigenvect_size(1);
            % Extract first n_betas elements from mu (assuming it's uniform anyway)
            mu_static = PCA_shape.mu(1:n_betas);
        else
            % Both are wrong - use model type to infer
            if nargin >= 4 && strcmp(model_type, 'smal')
                n_betas = 41;
            else
                n_betas = 16;  % Default for SMPL-X
            end
            mu_static = PCA_shape.mu(1:n_betas);
        end
    else
        % Use model type to infer
        if nargin >= 4 && strcmp(model_type, 'smal')
            n_betas = 41;
        else
            n_betas = 16;
        end
        mu_static = PCA_shape.mu(1:n_betas);
    end
elseif (mu_size(1) > mu_size(2)) && (mu_size(2) >= 10) && (mu_size(2) <= 50)
    % Betas are [num_frames x num_betas] - transpose to [num_betas x num_frames] first
    n_betas = mu_size(2);  % Number of beta components
    mu_transposed = PCA_shape.mu';
    % Extract mean across time or use first frame
    if size(mu_transposed, 2) > 1
        mu_static = mean(mu_transposed, 2);  % [num_betas x 1]
    else
        mu_static = mu_transposed;  % Already static
    end
else
    % Betas are [num_betas x num_frames] - standard format
    n_betas = mu_size(1);
    if mu_size(2) > 1
        % Time-varying: take mean across time
        mu_static = mean(PCA_shape.mu, 2);  % [num_betas x 1]
    else
        % Already static
        mu_static = PCA_shape.mu(:);  % Ensure column vector
    end
end

% Verify n_betas matches eigenvects dimension
if iscell(PCA_shape.eigenvects) && ~isempty(PCA_shape.eigenvects)
    eigenvect_n_betas = size(PCA_shape.eigenvects{1}, 1);
    % Handle case where eigenvect might be [n_betas x n_frames]
    if size(PCA_shape.eigenvects{1}, 2) > 1
        % Extract first column
        eigenvect_n_betas = size(PCA_shape.eigenvects{1}, 1);
    end
    if eigenvect_n_betas ~= n_betas
        % Use the dimension from mu
    end
end

% The shape
for i=1:params.n_samples,
    % random values along each of the principal directions
    % Ensure that the random numbers are between [-range, +range]
    alpha = (rand(1, n_modes)*params.range - 0.5)/0.5 .* sqrt(abs(PCA_shape.eigenvals(:)'));  % Use abs() to handle negative eigenvalues (numerical noise)
    
    % Start with mean shape (static betas)
    betas_static = mu_static;
    
    % Add variation along each mode
    for j=1:n_modes
        if abs(PCA_shape.eigenvals(j)) > 1e-10  % Only use modes with significant variance
            if iscell(PCA_shape.eigenvects)
                eigenvect_j = PCA_shape.eigenvects{j};
                % Handle case where eigenvect might be [n_betas x n_frames]
                if size(eigenvect_j, 2) > 1
                    % Extract first column (static beta component)
                    eigenvect_j = eigenvect_j(:, 1);
                end
                % Ensure correct size
                if size(eigenvect_j, 1) > n_betas
                    % If eigenvect is too large, it might be buggy PCA
                    % Check if it's uniform (all same values) - if so, we can't use it
                    if std(eigenvect_j) < 1e-6
                        warning('Eigenvector %d is uniform (likely buggy PCA). Skipping this mode.', j);
                        continue;  % Skip this mode
                    end
                    eigenvect_j = eigenvect_j(1:n_betas);
                elseif size(eigenvect_j, 1) < n_betas
                    % Pad with zeros
                    eigenvect_j = [eigenvect_j; zeros(n_betas - size(eigenvect_j, 1), 1)];
                end
                % Final check: if eigenvect is uniform, skip it
                if std(eigenvect_j) < 1e-6
                    warning('Eigenvector %d is uniform after extraction. Skipping this mode.', j);
                    continue;  % Skip this mode
                end
            else
                % Matrix format
                eigenvect_j = PCA_shape.eigenvects(:, j);
                % Handle case where eigenvect might be [n_betas x n_frames]
                if size(eigenvect_j, 2) > 1
                    % Extract first column
                    eigenvect_j = eigenvect_j(:, 1);
                end
                % Ensure correct size
                if size(eigenvect_j, 1) > n_betas
                    % If eigenvect is too large, it might be buggy PCA
                    % Check if it's uniform (all same values) - if so, we can't use it
                    if std(eigenvect_j) < 1e-6
                        warning('Eigenvector %d is uniform (likely buggy PCA). Skipping this mode.', j);
                        continue;  % Skip this mode
                    end
                    eigenvect_j = eigenvect_j(1:n_betas);
                elseif size(eigenvect_j, 1) < n_betas
                    eigenvect_j = [eigenvect_j; zeros(n_betas - size(eigenvect_j, 1), 1)];
                end
                % Final check: if eigenvect is uniform, skip it
                if std(eigenvect_j) < 1e-6
                    warning('Eigenvector %d is uniform after extraction. Skipping this mode.', j);
                    continue;  % Skip this mode
                end
            end
            betas_static = betas_static + alpha(j) * eigenvect_j;
        end
    end
    
    % Store static betas (will be replicated across time later)
    random_bodies{i}.betas = betas_static;
end

% The pose
n_modes = numel(PCA_pose.eigenvals);

for i=1:params.n_samples,
    % random values along each of the principal directions
    alpha = (rand(1, n_modes)*params.range - 0.5)/0.5 .* sqrt(PCA_pose.eigenvals(:)');     % random nymbers between -1 and 1
    
    % random pose
    start_point = PCA_pose.mu;
    direction   = alpha(1) * PCA_pose.eigenvects(:, 1);
    
    for j=2:n_modes        
         direction   = direction + alpha(j) * PCA_pose.eigenvects(:, j);
    end
    
    random_bodies{i}.poses =  SE3_shoot_vector(start_point, direction);  
    
end

% time
% Determine number of frames from pose trajectory
% PCA_pose.mu is a cell array of [4x4xN] matrices, one per joint
if iscell(PCA_pose.mu)
    n_frames = size(PCA_pose.mu{1}, 3);
else
    % Fallback: use default or check from generated poses
    if ~isempty(random_bodies{1}.poses)
        if iscell(random_bodies{1}.poses)
            n_frames = size(random_bodies{1}.poses{1}, 3);
        else
            n_frames = 200;  % Default
        end
    else
        n_frames = 200;  % Default
    end
end

% Replicate static betas across time frames to match pose dimensions
% Betas should be [n_betas x n_frames] in SE3 format
for i=1:params.n_samples,
    % Ensure betas is static [n_betas x 1]
    if size(random_bodies{i}.betas, 2) > 1
        % Already time-varying, use as-is
        % But ensure correct orientation
        if size(random_bodies{i}.betas, 1) < size(random_bodies{i}.betas, 2)
            random_bodies{i}.betas = random_bodies{i}.betas';
        end
    else
        % Static: replicate across time [n_betas x 1] -> [n_betas x n_frames]
        random_bodies{i}.betas = repmat(random_bodies{i}.betas, 1, n_frames);
    end
    
    random_bodies{i}.timestamp = linspace(0, 1, n_frames);
    % Preserve model_type if provided
    if ~isempty(model_type)
        random_bodies{i}.model_type = model_type;
    end
end

