function [surfaces_n, gams, PCA_shape, PCA_pose] = SE3_computeStatistics(surfaces, stat_params)
%
% Computes 
% - the aligned surfaces (surfaces_n)
% - the gamas used to align each surface to the mean
% - the mean (mu_surface - ready for rendering) - Is it needed?? 
% - The PCA on the shape
% - The PCA on the pose
%
% Note that the returned eigenvectors are shooting vectors in the tangent
% space to SE(3) at the mean
%
% Input:
% - Surfaces in SE3
% - stat_params
%
% Output
% - surfaces_n: surfaces aligned to the computed mean in SE3
% - gams: the diffeos used to align the surfaces
% - PCA_shape - PCA on the betas
% - PCA_pose - is SE(3)
%%

if nargin < 2 || ~isfield(stat_params, 'n_modes')
    stat_params.n_modes = 10;
end
if nargin < 2 || ~isfield(stat_params, 'ITER')
    stat_params.ITER = 10;
end

if nargin < 2 || ~isfield(stat_params, 'joints_hierarchy')
    error('SE3_computeStatistics requires stat_params with fields n_modes and joints_hierarchy.');
end

n_surfaces = numel(surfaces);
for i=1:n_surfaces    
    S{i} = surfaces{i}.poses;
end

%% 2. PCA on pose
%% 2.1. Compute the mean and temporally align the surfaces onto the mean
[S_mu, Reg_S, gams] = se3_sequence_mean(S, stat_params);
 
%% 2.2. Compute the modes of variation in the SRVF space
% Getting the shooting vectors from the mean to each registered input sample
[eigenvals, eigenvects] = doPCA_SE3(S_mu, Reg_S, stat_params.n_modes);

PCA_pose.mu = S_mu;                 % in SE3
PCA_pose.eigenvects = eigenvects;   % shooting vectors
PCA_pose.eigenvals  = eigenvals;

%% 3. PCA on betas (the shape component)
% the mean - compute mean of betas across all surfaces
% Betas can be in two formats:
%   - [num_betas x num_frames] (standard format, e.g., [16 x 96] or [41 x 96])
%   - [num_frames x num_betas] (transposed format, e.g., [96 x 41])
% For PCA on shape, we compute mean across both time and subjects
% Since betas are typically constant across time, this simplifies to mean across subjects
% The code automatically detects the format and handles both cases

% Extract static representation: mean across time for each subject, then mean across subjects
% Handle both formats: [num_betas x num_frames] or [num_frames x num_betas]
surfaces_static_betas = surfaces;
beta_dims = size(surfaces{1}.betas);
% Detect format: if rows > columns and columns is reasonable (16-100), likely [num_frames x num_betas]
is_transposed_format = (beta_dims(1) > beta_dims(2)) && (beta_dims(2) >= 16) && (beta_dims(2) <= 100);

if is_transposed_format
    % Betas are [num_frames x num_betas] - transpose to [num_betas x num_frames] first
    n_betas = beta_dims(2);  % Number of beta components
    for i=1:n_surfaces
        % Transpose to [num_betas x num_frames], then take mean across time
        betas_transposed = surfaces{i}.betas';
        if size(betas_transposed, 2) > 1
            surfaces_static_betas{i}.betas = mean(betas_transposed, 2);  % [num_betas x 1]
        else
            surfaces_static_betas{i}.betas = betas_transposed;  % Already static
        end
    end
else
    % Betas are [num_betas x num_frames] - standard format
    n_betas = size(surfaces{1}.betas, 1);  % Get number of betas from first surface
    for i=1:n_surfaces
        % Take mean across time dimension for each subject [num_betas x N] -> [num_betas x 1]
        if size(surfaces{i}.betas, 2) > 1
            surfaces_static_betas{i}.betas = mean(surfaces{i}.betas, 2);
        else
            surfaces_static_betas{i}.betas = surfaces{i}.betas;  % Already static
        end
        
        % Ensure consistent size (pad or truncate if needed)
        current_n_betas = size(surfaces_static_betas{i}.betas, 1);
        if current_n_betas ~= n_betas
            % Use the maximum size found
            n_betas = max(n_betas, current_n_betas);
        end
    end
end

% Ensure all betas have the same size
for i=1:n_surfaces
    current_betas = surfaces_static_betas{i}.betas;
    current_size = size(current_betas, 1);
    if current_size < n_betas
        % Pad with zeros
        surfaces_static_betas{i}.betas = [current_betas; zeros(n_betas - current_size, 1)];
    elseif current_size > n_betas
        % Truncate
        surfaces_static_betas{i}.betas = current_betas(1:n_betas, :);
    end
end

% Compute overall mean across subjects
first_betas = surfaces_static_betas{1}.betas;
PCA_shape.mu = first_betas;
for i=2:n_surfaces
    PCA_shape.mu = PCA_shape.mu + surfaces_static_betas{i}.betas;
end
PCA_shape.mu = PCA_shape.mu / n_surfaces;

[PCA_shape.eigenvects, PCA_shape.eigenvals] = performPCA_shape(surfaces_static_betas, PCA_shape.mu, ...
                                                               stat_params.n_modes);

%% 4. The temporally-aligned surfaces
for i=1:n_surfaces
    % The poses
    surfaces_n{i}.poses = Reg_S{i};
    
    % The betas - should be STATIC (use first frame's beta)
    % Betas should not change over time - use first frame's beta for all frames
    % Handle both formats: [num_betas x num_frames] or [num_frames x num_betas]
    beta_dims = size(surfaces{i}.betas);
    is_transposed_format = (beta_dims(1) > beta_dims(2)) && (beta_dims(2) >= 16) && (beta_dims(2) <= 100);
    
    if is_transposed_format
        % Betas are [num_frames x num_betas] - extract first row (first frame)
        first_frame_beta = surfaces{i}.betas(1, :)';  % [num_betas x 1]
        surfaces_n{i}.betas = repmat(first_frame_beta, 1, size(surfaces_n{i}.poses{1}, 3));
    else
        % Betas are [num_betas x num_frames] - standard format
        if size(surfaces{i}.betas, 2) > 1
            first_frame_beta = surfaces{i}.betas(:, 1);  % [num_betas x 1]
            surfaces_n{i}.betas = repmat(first_frame_beta, 1, size(surfaces_n{i}.poses{1}, 3));
        else
            surfaces_n{i}.betas = repmat(surfaces{i}.betas, 1, size(surfaces_n{i}.poses{1}, 3));
        end
    end
    
    % The trans
    % surfaces_n{i}.trans = Group_Action_by_Gamma_Coord(surfaces{i}.trans, gams{i}{1});
end

return;