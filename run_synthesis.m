function output_dir = run_synthesis(pca_dir, n_samples, options)
%% Generate New Motions from PCA Results
% This function:
% 1. Loads PCA statistics from run_pca output directory
% 2. Generates new motion sequences by sampling from the PCA space
% 3. Applies temporal smoothing to ensure smooth synthesized motions
% 4. Saves synthesized motions and generates visualizations
%
% Inputs:
%   pca_dir    - Path to run_pca output directory (should contain
%                'Statistics/PCA_shape.mat' and 'Statistics/PCA_pose.mat')
%   n_samples  - Number of new motions to generate (default: 10)
%   options    - Struct with optional parameters (optional):
%     .n_modes      - Number of PCA modes to use for synthesis (default: 10)
%                     Limited by the number of modes computed in PCA
%     .sigma_range  - Standard deviation range for sampling (default: 1.5)
%                     Motions will be sampled within ±sigma_range standard deviations
%                     Higher values create more variation from the mean
%     .visualize    - Generate GIF visualizations (default: true)
%     .output_dir   - Custom output directory (default: auto-generated
%                     timestamped directory under 'experiments/')
%
% Output:
%   output_dir - Path to directory where synthesized motions are saved
%                Contains:
%                - synthesized_motions/: Generated motion files (synthesized_motion_001.mat, ...)
%                - visualizations/: Individual GIF files for each synthesized motion
%
% Example:
%   % Basic usage: Just provide PCA directory path (generates 10 motions by default)
%   run_synthesis('experiments/run_20260119_235306_pca');
%
%   % Generate more motions with custom parameters (optional)
%   run_synthesis('experiments/run_20260119_235306_pca', 20, ...
%       struct('n_modes', 15, 'sigma_range', 2.0));

% Auto-setup: add paths and initialize environment
if ~exist('setup', 'file') || isempty(which('setup'))
    addpath('src');
end
if exist('setup', 'file')
    setup();
end

if nargin < 2, n_samples = []; end
if nargin < 3, options = struct(); end

% Set default options
if isempty(n_samples), n_samples = 10; end
if ~isfield(options, 'n_modes'), options.n_modes = 10; end
if ~isfield(options, 'sigma_range'), options.sigma_range = 1.5; end
if ~isfield(options, 'visualize'), options.visualize = true; end

% Check inputs
if ~exist(pca_dir, 'dir')
    error('PCA directory not found: %s', pca_dir);
end

stats_dir = fullfile(pca_dir, 'Statistics');
pca_shape_file = fullfile(stats_dir, 'PCA_shape.mat');
pca_pose_file = fullfile(stats_dir, 'PCA_pose.mat');

if ~exist(pca_shape_file, 'file')
    error('PCA_shape.mat not found: %s', pca_shape_file);
    end
if ~exist(pca_pose_file, 'file')
    error('PCA_pose.mat not found: %s', pca_pose_file);
    end

% Setup output directory
if isfield(options, 'output_dir') && ~isempty(options.output_dir)
    output_dir = options.output_dir;
else
    [~, pca_name, ~] = fileparts(pca_dir);
    output_dir = fullfile('experiments', sprintf('run_%s_synthesis_%d_samples', ...
        datestr(now, 'yyyymmdd_HHMMSS'), n_samples));
end

% Load PCA statistics
load(pca_shape_file, 'PCA_shape');
load(pca_pose_file, 'PCA_pose');

% Determine model type from mean motion if available
model_type = [];
mean_motion_file = fullfile(stats_dir, 'mean', 'mean_motion.mat');
if exist(mean_motion_file, 'file')
    mean_motion = loadMotionFromFile(mean_motion_file);
    if isfield(mean_motion, 'model_type')
        model_type = mean_motion.model_type;
    end
end
if isempty(model_type)
    model_type = 'smplx';  % Default
    end

    % Determine available modes
    available_modes = min(numel(PCA_shape.eigenvals), numel(PCA_pose.eigenvals));
actual_n_modes = min(options.n_modes, available_modes);
if actual_n_modes ~= options.n_modes
    warning('Adjusting from %d to %d modes (limited by PCA)', options.n_modes, actual_n_modes);
    end

% Generate random motions
random_params = struct('n_samples', n_samples, 'range', options.sigma_range);
random_motions_SE3 = generateRandomBodies(PCA_shape, PCA_pose, random_params, model_type);

% Setup output directories
motions_dir = ensure_dir(fullfile(output_dir, 'synthesized_motions'));
vis_dir = ensure_dir(fullfile(output_dir, 'visualizations'));

% Process and save synthesized motions
synthesized_files = cell(1, n_samples);

for i = 1:n_samples
    motion_SE3 = random_motions_SE3{i};
    motion_smplx = SE3_to_SMPLX(motion_SE3);
    
    % Apply temporal smoothing to synthesized motions
    motion_smplx.poses = smooth_axis_angle_sequence(motion_smplx.poses);
    
    % Apply smoothing to joints using moving average
    if isfield(motion_smplx, 'joints') && ~isempty(motion_smplx.joints)
        window_size = 3;
        kernel = ones(window_size, 1) / window_size;
        for joint_idx = 1:size(motion_smplx.joints, 3)
            for dim = 1:3
                smoothed = conv(motion_smplx.joints(:, dim, joint_idx), kernel, 'same');
                motion_smplx.joints(:, dim, joint_idx) = smoothed;
            end
        end
    end
    
    % Apply smoothing to poses
    window_size = 3;
    kernel = ones(window_size, 1) / window_size;
    for param_idx = 1:size(motion_smplx.poses, 2)
        motion_smplx.poses(:, param_idx) = conv(motion_smplx.poses(:, param_idx), kernel, 'same');
    end
    
    if ~isfield(motion_smplx, 'model_type')
        motion_smplx.model_type = model_type;
    end
    if ~isfield(motion_smplx, 'fname')
        motion_smplx.fname = sprintf('synthesized_motion_%03d', i);
    end

    filename = sprintf('synthesized_motion_%03d.mat', i);
    filepath = fullfile(motions_dir, filename);
    saveSequence(motion_smplx, filepath);
    synthesized_files{i} = filepath;
end

% Generate visualizations if requested
if options.visualize
    vis_params = {'Spacing', 1.0, 'FPS', 15, 'SkipRate', 2};

for i = 1:n_samples
        [~, name, ~] = fileparts(synthesized_files{i});
        individual_gif = fullfile(vis_dir, [name, '.gif']);
        visualize_motions({synthesized_files{i}}, individual_gif, ...
            'Title', sprintf('Synthesized Motion %d', i), ...
            vis_params{:});
    end
end

end

function dir_path = ensure_dir(dir_path)
    if ~exist(dir_path, 'dir'), mkdir(dir_path); end
end
