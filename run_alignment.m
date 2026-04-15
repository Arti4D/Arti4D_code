function [aligned_motion, gamma] = run_alignment(motion1_or_path, motion2_or_path, options)
%% Align Two Motions Temporally
% This function:
% 1. Loads two motion sequences (from file paths or motion structs)
% 2. Converts them to SE3 format
% 3. Aligns the second motion to the first motion temporally using SE(3) warping
% 4. Returns the aligned motion and the alignment gamma function
%
% Inputs:
%   motion1_or_path - Reference motion: file path (.npz, .npy, or .mat) OR motion struct
%                     This motion serves as the temporal template
%   motion2_or_path - Motion to align: file path (.npz, .npy, or .mat) OR motion struct
%                     This motion will be temporally warped to match motion1
%   options - Struct with optional parameters (optional):
%     .target_frames - Target frame count for resampling (default: 200)
%                      Only used when loading from file paths
%                      Both motions will be resampled to this frame count
%     .save_results - Save results to file (default: false)
%                     If true, saves aligned motion and gamma to output directory
%     .visualize - Generate visualization GIF (default: false, or true if save_results is true)
%     .output_dir - Output directory for saving results (default: auto-generated)
%
% Outputs:
%   aligned_motion - Aligned version of motion2 (aligned to motion1)
%                    Has the same temporal structure as motion1
%                    Betas are preserved from motion1
%   gamma - Alignment function (maps aligned time to original time)
%           Gamma(t) maps from aligned time domain to original time domain of motion2
%
% Example:
%   % Using file paths (no saving)
%   [aligned, gam] = run_alignment('data/test/1.npz', 'data/test/2.npz');
%   
%   % Save results to file with visualization
%   [aligned, gam] = run_alignment('data/test/1.npz', 'data/test/2.npz', ...
%       struct('save_results', true, 'visualize', true));
%   
%   % Custom output directory
%   [aligned, gam] = run_alignment('data/test/1.npz', 'data/test/2.npz', ...
%       struct('save_results', true, 'visualize', true, 'output_dir', 'my_results'));
%   
%   % Using motion structs
%   motion1 = loadMotionFromFile('data/test/1.npz');
%   motion2 = loadMotionFromFile('data/test/2.npz');
%   [aligned, gam] = run_alignment(motion1, motion2);

% Auto-setup: add paths and initialize environment
if ~exist('setup', 'file') || isempty(which('setup'))
    addpath('src');
end
if exist('setup', 'file')
    setup();
end

if nargin < 3, options = struct(); end
if ~isfield(options, 'target_frames'), options.target_frames = 200; end
if ~isfield(options, 'save_results'), options.save_results = false; end
if ~isfield(options, 'visualize'), options.visualize = options.save_results; end

% Load motions if needed
motion1 = load_if_path(motion1_or_path, options.target_frames);
motion2 = load_if_path(motion2_or_path, options.target_frames);

% Convert to SE3 and align
source_se3 = toSE3({motion1});
target_se3 = toSE3({motion2});
[~, ~, ~, ~, ~, target_aligned_poses, gam] = ...
    se3_warp_trajectory(source_se3{1}.poses, target_se3{1}.poses, ...
    {1:length(source_se3{1}.poses)});

% Create aligned SE3 structure
target_aligned_se3 = target_se3{1};
target_aligned_se3.poses = target_aligned_poses;
target_aligned_se3.betas = source_se3{1}.betas;
target_aligned_se3.timestamp = source_se3{1}.timestamp;
if isfield(target_aligned_se3, 'trans')
    target_aligned_se3 = rmfield(target_aligned_se3, 'trans');
end

aligned_motion = SE3_to_SMPLX(target_aligned_se3);
gamma = gam{1};

% Save results if requested
if options.save_results || options.visualize
    [~, name1, ~] = fileparts(char(motion1_or_path));
    [~, name2, ~] = fileparts(char(motion2_or_path));
    if isfield(options, 'output_dir') && ~isempty(options.output_dir)
        output_dir = options.output_dir;
    else
        output_dir = fullfile('experiments', sprintf('run_%s_alignment_%s_to_%s', ...
            datestr(now, 'yyyymmdd_HHMMSS'), name1, name2));
    end
    results_dir = ensure_dir(fullfile(output_dir, 'results'));
    
    if options.save_results
        saveSequence(motion1, fullfile(results_dir, 'source_original.mat'));
        saveSequence(motion2, fullfile(results_dir, 'target_original.mat'));
        saveSequence(aligned_motion, fullfile(results_dir, 'target_aligned.mat'));
        save(fullfile(results_dir, 'gamma_function.mat'), 'gamma');
    end
    
    % Visualize if requested
    if options.visualize
        vis_dir = ensure_dir(fullfile(output_dir, 'visualizations'));
        % Save temporary files for visualization if not already saved
        if ~options.save_results
            temp_source = fullfile(results_dir, 'source_original.mat');
            temp_target = fullfile(results_dir, 'target_original.mat');
            temp_aligned = fullfile(results_dir, 'target_aligned.mat');
            saveSequence(motion1, temp_source);
            saveSequence(motion2, temp_target);
            saveSequence(aligned_motion, temp_aligned);
        else
            temp_source = fullfile(results_dir, 'source_original.mat');
            temp_target = fullfile(results_dir, 'target_original.mat');
            temp_aligned = fullfile(results_dir, 'target_aligned.mat');
        end
        
        visualize_motions({temp_source, temp_target, temp_aligned}, ...
            fullfile(vis_dir, 'alignment_result.gif'), ...
            'Labels', {'source', 'target_original', 'target_aligned'}, ...
            'Title', sprintf('Alignment - %s to %s', name1, name2), ...
            'Spacing', 1.0, 'FPS', 15, 'SkipRate', 2);
    end
end

end

function motion = load_if_path(motion_or_path, target_frames)
    if ischar(motion_or_path) || isstring(motion_or_path)
        motion = loadMotionFromFile(motion_or_path, ...
            struct('auto_resample', true, 'target_frames', target_frames));
    elseif isstruct(motion_or_path)
        motion = motion_or_path;
    else
        error('Input must be a file path (string) or motion struct');
    end
end

function dir_path = ensure_dir(dir_path)
    if ~exist(dir_path, 'dir'), mkdir(dir_path); end
end
