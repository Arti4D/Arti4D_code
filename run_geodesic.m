function output_dir = run_geodesic(file_path1, file_path2, visualize, options)
%% Compute Geodesic Path Between Two Motions
% This function:
% 1. Loads two motion sequences from file paths
% 2. Aligns them temporally (alignment is handled internally by computeGeodesic)
% 3. Computes the geodesic path (interpolation) between the aligned motions in SE(3) space
% 4. Optionally visualizes the geodesic path with samples at different interpolation values
%
% Inputs:
%   file_path1 - Full path to first motion file (.npz, .npy, or .mat)
%   file_path2 - Full path to second motion file (.npz, .npy, or .mat)
%   visualize - Boolean, whether to generate visualization (default: true)
%   options - Struct with optional parameters (optional):
%     .n_geodesic_samples - Number of samples along geodesic path (default: 5)
%                           Samples are evenly spaced from source to target
%     .output_dir - Custom output directory (default: auto-generated timestamped directory)
%     .target_frames - Target frame count for resampling (default: 200)
%
% Output:
%   output_dir - Path to output directory
%                Contains:
%                - results/source_original.mat: Original first motion
%                - results/target_original.mat: Original second motion
%                - results/source_aligned.mat: Aligned first motion
%                - results/target_aligned.mat: Aligned second motion
%                - results/gamma_functions.mat: Alignment gamma function
%                - results/geodesic_samples/: Geodesic samples at different alpha values
%                - visualizations/geodesic_path.gif: Visualization of geodesic path
%
% Example:
%   % Basic usage
%   run_geodesic('data/test/1.npz', 'data/test/2.npz', true);
%   
%   % With more geodesic samples
%   run_geodesic('data/test/1.npz', 'data/test/2.npz', true, ...
%       struct('n_geodesic_samples', 10));
%   
%   % Without visualization
%   run_geodesic('data/test/1.npz', 'data/test/2.npz', false);
%   
%   % With all options
%   run_geodesic('data/test/1.npz', 'data/test/2.npz', true, ...
%       struct('n_geodesic_samples', 8, 'target_frames', 300, ...
%       'output_dir', 'custom_output'));

% Auto-setup: add paths and initialize environment
if ~exist('setup', 'file') || isempty(which('setup'))
    addpath('src');
end
if exist('setup', 'file')
    setup();
end

if nargin < 3, visualize = true; end
if nargin < 4, options = struct(); end
if ~isfield(options, 'n_geodesic_samples'), options.n_geodesic_samples = 5; end
if ~isfield(options, 'target_frames'), options.target_frames = 200; end

% Load motions
load_opts = struct('auto_resample', true, 'target_frames', options.target_frames);
motion1 = loadMotionFromFile(file_path1, load_opts);
motion2 = loadMotionFromFile(file_path2, load_opts);

% Convert to SE3 and normalize
normalize_params = struct('doTranslation', 1, 'doRotation', 1);
source_se3_temp = toSE3({motion1});
target_se3_temp = toSE3({motion2});
source_se3_normalized = normalize4DSequence(source_se3_temp{1}, normalize_params);
target_se3_normalized = normalize4DSequence(target_se3_temp{1}, normalize_params);

% Compute geodesic (includes alignment)
n_joints = length(source_se3_normalized.poses);
[~, ~, ~, ~, geod, gam, source_aligned, target_aligned] = ...
    computeGeodesic(source_se3_normalized, target_se3_normalized, ...
    struct('joints_hierarchy', {{1:n_joints}}, 'n_levels', 3));

% Setup output directory
[~, name1, ~] = fileparts(file_path1);
[~, name2, ~] = fileparts(file_path2);
if isfield(options, 'output_dir') && ~isempty(options.output_dir)
    output_dir = options.output_dir;
else
    output_dir = fullfile('experiments', sprintf('run_%s_geodesic_%s_%s', ...
        datestr(now, 'yyyymmdd_HHMMSS'), name1, name2));
end
results_dir = ensure_dir(fullfile(output_dir, 'results'));
geod_dir = ensure_dir(fullfile(results_dir, 'geodesic_samples'));

% Save results
saveSequence(motion1, fullfile(results_dir, 'source_original.mat'));
saveSequence(motion2, fullfile(results_dir, 'target_original.mat'));

% Ensure source_aligned and target_aligned preserve their original betas
% source_aligned should keep source betas, target_aligned should keep target betas
source_aligned_smplx = SE3_to_SMPLX(source_aligned);
target_aligned_smplx = SE3_to_SMPLX(target_aligned);

% Restore original betas from original motions (before normalization)
source_aligned_smplx.betas = motion1.betas;
target_aligned_smplx.betas = motion2.betas;

saveSequence(source_aligned_smplx, fullfile(results_dir, 'source_aligned.mat'));
saveSequence(target_aligned_smplx, fullfile(results_dir, 'target_aligned.mat'));
gamma_data = struct('gamma', gam{1});
save(fullfile(results_dir, 'gamma_functions.mat'), 'gamma_data');

% Save geodesic samples
n_samples = min(options.n_geodesic_samples, length(geod));
sample_indices = round(linspace(1, length(geod), n_samples));
geod_paths = {};
geod_labels = {};

for i = 1:n_samples
    idx = sample_indices(i);
    alpha = (idx - 1) / (length(geod) - 1);
    geod_path = fullfile(geod_dir, sprintf('geodesic_%.2f.mat', alpha));
    saveSequence(SE3_to_SMPLX(geod{idx}), geod_path);
    if visualize
        geod_paths{end+1} = geod_path;
        geod_labels{end+1} = sprintf('alpha_%.2f', alpha);
    end
end

% Visualize
if visualize
    vis_dir = ensure_dir(fullfile(output_dir, 'visualizations'));
    visualize_motions(geod_paths, fullfile(vis_dir, 'geodesic_path.gif'), ...
                     'Labels', geod_labels, ...
                     'Title', sprintf('Geodesic Path - %s vs %s', name1, name2), ...
                     'Spacing', 1.0, 'FPS', 15, 'SkipRate', 2);
end

end

function dir_path = ensure_dir(dir_path)
    if ~exist(dir_path, 'dir'), mkdir(dir_path); end
end
