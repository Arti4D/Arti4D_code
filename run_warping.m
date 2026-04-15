function output_dir = run_warping(file_path, visualize, options)
%% Run Random Diffeomorphic Warping and Alignment
% This function:
% 1. Loads a motion sequence from file path
% 2. Applies random diffeomorphic warping to create a warped version
% 3. Aligns the warped motion back to the original using temporal alignment
% 4. Optionally visualizes the results showing original, warped, and aligned motions
%
% Inputs:
%   file_path - Full path to motion file (.npz, .npy, or .mat)
%   visualize - Boolean, whether to generate visualization (default: true)
%   options - Struct with optional parameters (optional):
%     .warp_strength - Controls warping intensity (default: 2.0)
%                      Higher values create more pronounced temporal distortions
%     .output_dir - Custom output directory (default: auto-generated timestamped directory)
%     .target_frames - Target frame count for resampling (default: 200)
%
% Output:
%   output_dir - Path to output directory
%                Contains:
%                - results/source_original.mat: Original motion
%                - results/target_warped.mat: Warped motion
%                - results/target_aligned.mat: Aligned (recovered) motion
%                - results/gamma_functions.mat: True and estimated gamma functions
%                - visualizations/warping_demo.gif: Visualization of all three motions
%
% Example:
%   % Basic usage
%   run_warping('data/test/1.npz', true);
%   
%   % With custom warp strength
%   run_warping('data/test/1.npz', true, struct('warp_strength', 3.0));
%   
%   % Without visualization
%   run_warping('data/test/1.npz', false);
%   
%   % With all options
%   run_warping('data/test/1.npz', true, struct('warp_strength', 2.5, ...
%       'target_frames', 300, 'output_dir', 'custom_output'));

% Auto-setup: add paths and initialize environment
if ~exist('setup', 'file') || isempty(which('setup'))
    addpath('src');
end
if exist('setup', 'file')
    setup();
end

if nargin < 2, visualize = true; end
if nargin < 3, options = struct(); end
if ~isfield(options, 'warp_strength'), options.warp_strength = 2.0; end
if ~isfield(options, 'target_frames'), options.target_frames = 200; end

% Load and warp
source_motion = loadMotionFromFile(file_path, ...
    struct('auto_resample', true, 'target_frames', options.target_frames));
[warped_motion, gamma_true] = randomResampleMotion(source_motion, ...
    struct('warp_strength', options.warp_strength));

% Align warped motion back to original
[target_aligned, gamma_estimated] = run_alignment(source_motion, warped_motion);

% Setup output directory
[~, name, ~] = fileparts(file_path);
if isfield(options, 'output_dir') && ~isempty(options.output_dir)
    output_dir = options.output_dir;
else
    output_dir = fullfile('experiments', sprintf('run_%s_warping_%s_warp%.1f', ...
        datestr(now, 'yyyymmdd_HHMMSS'), name, options.warp_strength));
end
results_dir = ensure_dir(fullfile(output_dir, 'results'));

% Save results
saveSequence(source_motion, fullfile(results_dir, 'source_original.mat'));
saveSequence(warped_motion, fullfile(results_dir, 'target_warped.mat'));
saveSequence(target_aligned, fullfile(results_dir, 'target_aligned.mat'));
save(fullfile(results_dir, 'gamma_functions.mat'), ...
    'gamma_true', 'gamma_estimated');

% Visualize
if visualize
    vis_dir = ensure_dir(fullfile(output_dir, 'visualizations'));
    visualize_motions({fullfile(results_dir, 'source_original.mat'), ...
                      fullfile(results_dir, 'target_warped.mat'), ...
                      fullfile(results_dir, 'target_aligned.mat')}, ...
                     fullfile(vis_dir, 'warping_demo.gif'), ...
                     'Labels', {'original', 'warped', 'aligned'}, ...
                     'Title', sprintf('Warping Demo - %s', name), ...
                     'Spacing', 1.0, 'FPS', 15, 'SkipRate', 2);
end

end

function dir_path = ensure_dir(dir_path)
    if ~exist(dir_path, 'dir'), mkdir(dir_path); end
end
