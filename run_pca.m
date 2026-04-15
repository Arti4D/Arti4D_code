function output_dir = run_pca(batch_alignment_dir, output_dir, options)
%% Compute PCA from Batch Alignment Results
% This function:
% 1. Loads aligned motions from run_batch_alignment output directory
% 2. Converts them to SE3 format and normalizes
% 3. Computes PCA statistics (mean, modes of variation) for both shape and pose
% 4. Saves PCA results (mean motion, shape/pose modes, aligned motions)
% 5. Generates visualizations showing mean motion and mode variations
%
% Inputs:
%   batch_alignment_dir - Path to run_batch_alignment output directory (should contain
%                         'results/aligned/' subdirectory with aligned motion files)
%   output_dir          - Directory to save PCA results (default: auto-generated
%                         timestamped directory under 'experiments/')
%   options             - Struct with optional parameters (optional):
%     .n_pca_modes      - Number of PCA modes to compute (default: 10)
%     .normalize         - Normalize SE3 sequences before PCA (default: true)
%     .save_modes        - Save mode variations (default: true)
%     .save_random       - Save random samples (default: false)
%     .visualize         - Generate GIF visualizations (default: true)
%                          Includes: mean motion, first 3 modes with sample variations
%
% Output:
%   output_dir - Path to directory where PCA results are saved
%                Contains:
%                - Statistics/mean/mean_motion.mat: Mean motion
%                - Statistics/PCA_shape.mat: Shape PCA structure
%                - Statistics/PCA_pose.mat: Pose PCA structure
%                - Statistics/aligned_to_mean/: Aligned motions
%                - Statistics/modes/: Mode variations (if save_modes=true)
%                - visualizations/: Mean motion and mode visualizations
%
% Example:
%   % Basic usage: Just provide alignment directory path
%   run_pca('experiments/run_20260119_231514_batch_alignment_coregistration');
%
%   % With custom parameters (optional)
%   run_pca('experiments/run_20260119_231514_batch_alignment_coregistration', [], ...
%       struct('n_pca_modes', 20));

% Auto-setup: add paths and initialize environment
if ~exist('setup', 'file') || isempty(which('setup'))
    addpath('src');
end
if exist('setup', 'file')
    setup();
end

if nargin < 2, output_dir = []; end
if nargin < 3, options = struct(); end

% Set default options
if isempty(output_dir)
    output_dir = fullfile('experiments', sprintf('run_%s_pca', ...
        datestr(now, 'yyyymmdd_HHMMSS')));
end
if ~isfield(options, 'n_pca_modes'), options.n_pca_modes = 10; end
if ~isfield(options, 'normalize'), options.normalize = true; end
if ~isfield(options, 'save_modes'), options.save_modes = true; end
if ~isfield(options, 'save_random'), options.save_random = false; end
if ~isfield(options, 'visualize'), options.visualize = true; end

% Check inputs
if ~exist(batch_alignment_dir, 'dir')
    error('Batch alignment directory not found: %s', batch_alignment_dir);
end

aligned_dir = fullfile(batch_alignment_dir, 'results', 'aligned');
if ~exist(aligned_dir, 'dir')
    error('Aligned motions directory not found: %s', aligned_dir);
end

% Setup output directories
stats_dir = ensure_dir(fullfile(output_dir, 'Statistics'));
aligned_output_dir = ensure_dir(fullfile(stats_dir, 'aligned_to_mean'));
mean_dir = ensure_dir(fullfile(stats_dir, 'mean'));
modes_dir = ensure_dir(fullfile(stats_dir, 'modes'));
vis_dir = ensure_dir(fullfile(output_dir, 'visualizations'));

% Find all aligned motion files
aligned_files = dir(fullfile(aligned_dir, '*.mat'));
if isempty(aligned_files)
    error('No aligned motion files found in: %s', aligned_dir);
end

% Load aligned motions
aligned_motions = cell(1, length(aligned_files));
for i = 1:length(aligned_files)
    file_path = fullfile(aligned_dir, aligned_files(i).name);
    aligned_motions{i} = loadMotionFromFile(file_path);
    
    % Ensure fname field exists
    if ~isfield(aligned_motions{i}, 'fname')
        [~, name, ~] = fileparts(aligned_files(i).name);
        aligned_motions{i}.fname = name;
    end
end

if length(aligned_motions) < 2
    error('Need at least 2 motions for PCA, but only found %d', length(aligned_motions));
end

% Convert to SE3 format and normalize
data_SE3 = toSE3(aligned_motions);
if options.normalize
    normalize_params = struct('doTranslation', 1, 'doRotation', 1);
    data_SE3_normalized = normalize4DSequences(data_SE3, normalize_params);
else
    data_SE3_normalized = data_SE3;
end

% Setup PCA parameters
% Get number of joints from the SE3 structure (poses is a cell array, one per joint)
n_joints = length(data_SE3_normalized{1}.poses);
stat_params.joints_hierarchy = {1:n_joints};
stat_params.n_modes = options.n_pca_modes;
stat_params.ITER = 10;

% Compute PCA statistics
[bodies_n, gams, PCA_shape, PCA_pose] = SE3_computeStatistics(data_SE3_normalized, stat_params);

% Save aligned motions (re-aligned to PCA mean)
for i = 1:length(bodies_n)
    aligned_motion_SE3 = bodies_n{i};
    aligned_motion_SE3.fname = data_SE3_normalized{i}.fname;
    aligned_motion_SE3.timestamp = data_SE3_normalized{i}.timestamp;
    aligned_motion_SE3.betas = repmat(extract_static_beta(data_SE3_normalized{i}.betas), ...
        1, size(bodies_n{i}.poses{1}, 3));
    if isfield(data_SE3_normalized{i}, 'model_type')
        aligned_motion_SE3.model_type = data_SE3_normalized{i}.model_type;
    end
    [~, name, ~] = fileparts(data_SE3_normalized{i}.fname);
    saveSequence(SE3_to_SMPLX(aligned_motion_SE3), ...
        fullfile(aligned_output_dir, ['aligned_', name, '.mat']));
end

% Save mean motion
mean_body_SE3 = struct();
mean_body_SE3.poses = PCA_pose.mu;
mean_body_SE3.betas = repmat(PCA_shape.mu, 1, size(PCA_pose.mu{1}, 3));
mean_body_SE3.timestamp = linspace(0, 1, size(PCA_pose.mu{1}, 3));
mean_body_SE3.fname = 'mean_motion';
if ~isempty(data_SE3_normalized) && isfield(data_SE3_normalized{1}, 'model_type')
    mean_body_SE3.model_type = data_SE3_normalized{1}.model_type;
end
saveSequence(SE3_to_SMPLX(mean_body_SE3), fullfile(mean_dir, 'mean_motion.mat'));

% Save PCA structures
save(fullfile(stats_dir, 'PCA_shape.mat'), 'PCA_shape');
save(fullfile(stats_dir, 'PCA_pose.mat'), 'PCA_pose');
save(fullfile(stats_dir, 'alignment_gammas.mat'), 'gams');

% Save mode variations if requested
if options.save_modes
    sampling_params = struct('n_modes', options.n_pca_modes, 'n_samples', 3, 'sigma_scale', 1.0);
    model_type = get_model_type(data_SE3_normalized);
    combined_modes_SE3 = sampleCombinedModes(PCA_shape, PCA_pose, sampling_params, model_type);
    [n, m] = size(combined_modes_SE3);
    for i = 1:n
        for j = 1:m
            saveSequence(SE3_to_SMPLX(combined_modes_SE3{i, j}), ...
                fullfile(modes_dir, sprintf('mode_%d_%d.mat', i, j)));
        end
    end
end

% Save random samples if requested
if options.save_random
    random_params = struct('n_samples', 10, 'range', 2.0);
    random_bodies = generateRandomBodies(PCA_shape, PCA_pose, random_params, ...
        get_model_type(data_SE3_normalized));
    random_dir = ensure_dir(fullfile(stats_dir, 'random'));
    for i = 1:length(random_bodies)
        saveSequence(SE3_to_SMPLX(random_bodies{i}), ...
            fullfile(random_dir, sprintf('random_%d.mat', i)));
    end
end

% Generate visualizations if requested
if options.visualize
    model_type = get_model_type(data_SE3_normalized);
    vis_params = {'Spacing', 1.0, 'FPS', 15, 'SkipRate', 2};
    
    % Visualize mean motion
    mean_path = fullfile(mean_dir, 'mean_motion.mat');
    visualize_motions({mean_path}, fullfile(vis_dir, '00_mean.gif'), ...
        'Labels', {'mean'}, 'Title', 'PCA Mean Motion', vis_params{:});
    
    % Visualize first 3 modes with sample variations
    n_modes_to_vis = min(3, options.n_pca_modes);
    temp_dir = fullfile(vis_dir, 'temp');
    if ~exist(temp_dir, 'dir'), mkdir(temp_dir); end
    
    for mode_idx = 1:n_modes_to_vis
        % Create PCA structs with only the current mode
        PCA_shape_single = extract_single_mode(PCA_shape, mode_idx);
        PCA_pose_single = extract_single_mode(PCA_pose, mode_idx);
        
        sampling_params = struct('n_modes', 1, 'n_samples', 5, 'sigma_scale', 2.0);
        mode_samples_SE3 = sampleCombinedModes(PCA_shape_single, PCA_pose_single, ...
            sampling_params, model_type);
        
        % Convert to SMPLX and save temporarily
        mode_paths = {};
        mode_labels = {};
        for sample_idx = 1:5
            temp_file = fullfile(temp_dir, sprintf('mode_%d_sample_%d.mat', mode_idx, sample_idx));
            try
                saveSequence(SE3_to_SMPLX(mode_samples_SE3{1, sample_idx}), temp_file);
                mode_paths{end+1} = temp_file;
                mode_labels{end+1} = sprintf('mode%d_%d', mode_idx, sample_idx);
            catch ME
                warning('Failed to save sample %d for mode %d: %s', sample_idx, mode_idx, ME.message);
            end
        end
        
        if length(mode_paths) < 2
            warning('Not enough valid samples for mode %d visualization (have %d, need at least 2)', ...
                mode_idx, length(mode_paths));
            continue;
        end
        
        % Visualize mode variations
        output_gif = fullfile(vis_dir, sprintf('0%d_mode_%d.gif', mode_idx + 1, mode_idx));
        visualize_motions(mode_paths, output_gif, 'Labels', mode_labels, ...
            'Title', sprintf('PCA Mode %d Variation', mode_idx), vis_params{:});
        
        % Clean up temp files
        cellfun(@delete, mode_paths);
    end
    rmdir(temp_dir);
end

end

function dir_path = ensure_dir(dir_path)
    if ~exist(dir_path, 'dir'), mkdir(dir_path); end
end

function beta = extract_static_beta(betas)
    if size(betas, 1) > size(betas, 2)
        beta = betas(1, :)';  % SMPLX format
    else
        beta = betas(:, 1);  % SE3 format
    end
end

function model_type = get_model_type(data_SE3_normalized)
    model_type = [];
    if ~isempty(data_SE3_normalized) && isfield(data_SE3_normalized{1}, 'model_type')
        model_type = data_SE3_normalized{1}.model_type;
    end
end

function PCA_single = extract_single_mode(PCA_struct, mode_idx)
    PCA_single = struct();
    PCA_single.mu = PCA_struct.mu;
    PCA_single.eigenvals = PCA_struct.eigenvals(mode_idx);
    if iscell(PCA_struct.eigenvects)
        PCA_single.eigenvects = {PCA_struct.eigenvects{mode_idx}};
    else
        PCA_single.eigenvects = PCA_struct.eigenvects(:, mode_idx);
    end
    % Set n_modes to 1 for single mode extraction
    PCA_single.n_modes = 1;
end
