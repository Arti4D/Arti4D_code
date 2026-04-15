function output_dir = run_batch_alignment(input_dir, output_dir, options)
%% Batch Alignment: Co-register All Motions in Directory(ies)
% This function:
% 1. Finds all motion files in the input directory(ies)
% 2. Performs co-registration (iterative alignment to mean) using se3_sequence_mean
% 3. Saves co-registered motions to output directory
% 4. Generates visualizations: unaligned, aligned, and mean motion
%
% Inputs:
%   input_dir - Directory or cell array of directories containing motion files to align
%               (.npz, .npy, or .mat). Can be:
%               - Single directory path (string): 'data/DFaust/chicken_wings'
%               - Multiple directories (cell array): {'data/DFaust/chicken_wings', 'data/DFaust/jumping_jacks'}
%   output_dir - Directory to save aligned motions (default: auto-generated timestamped directory)
%   options - Struct with optional parameters (optional):
%     .target_frames - Target frame count for resampling (default: 200)
%     .file_pattern - Pattern to match files (default: searches for both '*.npz' and '*.npy')
%                      If specified, only matches that pattern
%     .visualize - Generate visualizations (default: true)
%
% Output:
%   output_dir - Path to directory where co-registered motions are saved
%                Contains:
%                - results/unaligned/: Original unaligned motions
%                - results/aligned/: Co-registered motions
%                - results/mean_motion.mat: Mean motion
%                - visualizations/: 01_unaligned.gif, 02_aligned.gif, 03_mean.gif
%
% Example:
%   % Basic usage - just provide data directory path
%   run_batch_alignment('data/DFaust_test');
%   
%   % Multiple directories - co-register multiple actions
%   run_batch_alignment({'data/DFaust/chicken_wings', 'data/DFaust/jumping_jacks'});
%   
%   % Specify file pattern (optional - defaults to both *.npz and *.npy)
%   run_batch_alignment('data/Animal_motion/Walking', [], ...
%       struct('file_pattern', '*.npy'));
%   
%   % With custom parameters (optional)
%   run_batch_alignment('data/DFaust_test', [], ...
%       struct('target_frames', 300, 'visualize', true));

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
    output_dir = fullfile('experiments', sprintf('run_%s_batch_alignment_coregistration', ...
        datestr(now, 'yyyymmdd_HHMMSS')));
end
if ~isfield(options, 'target_frames'), options.target_frames = 200; end
if ~isfield(options, 'file_pattern'), options.file_pattern = ''; end  % Empty means search both .npz and .npy
if ~isfield(options, 'visualize'), options.visualize = true; end

% Normalize input_dir to cell array
if ischar(input_dir) || isstring(input_dir)
    input_dirs = {input_dir};
elseif iscell(input_dir)
    input_dirs = input_dir;
else
    error('input_dir must be a string or cell array of strings');
end

% Check inputs
for i = 1:length(input_dirs)
    if ~exist(input_dirs{i}, 'dir')
        error('Input directory not found: %s', input_dirs{i});
    end
end

% Find all motion files from all input directories
motion_files = {};
for dir_idx = 1:length(input_dirs)
    if isempty(options.file_pattern)
        % Default: search for both .npz and .npy files
        patterns = {'*.npz', '*.npy'};
    else
        % User specified pattern
        patterns = {options.file_pattern};
    end
    
    for pat_idx = 1:length(patterns)
        search_path = fullfile(input_dirs{dir_idx}, patterns{pat_idx});
        files = dir(search_path);
        for i = 1:length(files)
            if ~files(i).isdir
                file_path = fullfile(files(i).folder, files(i).name);
                motion_files{end+1} = file_path;
            end
        end
    end
end

output_dir = char(output_dir);

% Setup directories
results_dir = ensure_dir(fullfile(output_dir, 'results'));
unaligned_dir = ensure_dir(fullfile(results_dir, 'unaligned'));
aligned_dir = ensure_dir(fullfile(results_dir, 'aligned'));

% Process each motion file
load_opts = struct('auto_resample', true, 'target_frames', options.target_frames);
unaligned_paths = {}; aligned_paths = {}; aligned_motions = {};
successful_files = 0;

for file_idx = 1:length(motion_files)
    [~, name, ~] = fileparts(motion_files{file_idx});
    try
        original_motion = loadMotionFromFile(motion_files{file_idx}, load_opts);
        
        % Generate unique name: use filename for flat structure, action_subject for nested
        % For files in same directory, use filename to ensure uniqueness
        [file_folder, ~] = fileparts(motion_files{file_idx});
        [parent_folder, subject_name] = fileparts(file_folder);
        [~, action_name] = fileparts(parent_folder);
        
        % Use filename as base to ensure uniqueness within same directory
        % Only add action prefix if we have a clear nested structure
        if ~isempty(action_name) && ~strcmp(action_name, 'data') && ~strcmp(action_name, parent_folder) && ...
           ~strcmp(action_name, file_folder) && exist('subject_name', 'var') && ~isempty(subject_name) && ...
           ~strcmp(subject_name, action_name)
            unique_name = sprintf('%s_%s', action_name, name);
        else
            unique_name = name;
        end
        
        saveSequence(original_motion, fullfile(unaligned_dir, [unique_name, '.mat']));
        unaligned_paths{end+1} = fullfile(unaligned_dir, [unique_name, '.mat']);
        
        aligned_motion = original_motion;
        if size(aligned_motion.trans, 1) ~= options.target_frames
            aligned_motion = resampleMotion(aligned_motion, options.target_frames, 30);
        end
        gamma = linspace(0, 1, options.target_frames);
        aligned_motion.betas = original_motion.betas;  % Preserve original betas for PCA
        
        aligned_path = fullfile(aligned_dir, [unique_name, '_aligned.mat']);
        saveSequence(aligned_motion, aligned_path);
        aligned_paths{end+1} = aligned_path;
        aligned_motions{end+1} = aligned_motion;
        save(fullfile(results_dir, [unique_name, '_gamma.mat']), 'gamma');
        successful_files = successful_files + 1;
    catch ME
        warning('Failed to process %s: %s', name, ME.message);
    end
end

% Perform co-registration (iterative alignment to mean)
if successful_files > 0
    aligned_se3 = cell(1, length(aligned_motions));
    for i = 1:length(aligned_motions)
        temp_se3 = toSE3({aligned_motions{i}});
        aligned_se3{i} = temp_se3{1};
    end
    
    % Co-register using se3_sequence_mean
    n_joints = length(aligned_se3{1}.poses);
    stat_params = struct();
    stat_params.joints_hierarchy = {1:n_joints};
    stat_params.ITER = 10;
    
    [mean_poses, reg_poses, gams] = se3_sequence_mean(...
        cellfun(@(s) s.poses, aligned_se3, 'UniformOutput', false), stat_params);
    
    % Update aligned motions with co-registered poses
    % Preserve original betas from aligned_motions (not from aligned_se3)
    for i = 1:length(aligned_motions)
        aligned_se3{i}.poses = reg_poses{i};
        aligned_motion_smplx = SE3_to_SMPLX(aligned_se3{i});
        aligned_motion_smplx.betas = aligned_motions{i}.betas;
        [~, name, ~] = fileparts(aligned_paths{i});
        saveSequence(aligned_motion_smplx, aligned_paths{i});
    end
    
    % Save mean motion
    mean_se3 = aligned_se3{1};
    mean_se3.poses = mean_poses;
    all_betas = cellfun(@(s) extract_static_beta(s.betas), aligned_se3, 'UniformOutput', false);
    mean_betas = mean(cat(2, all_betas{:}), 2);
    n_frames = size(mean_poses{1}, 3);
    mean_se3.betas = repmat(mean_betas, 1, n_frames);
    mean_se3.timestamp = linspace(0, 1, n_frames);
    
    mean_path = fullfile(results_dir, 'mean_motion.mat');
    saveSequence(SE3_to_SMPLX(mean_se3), mean_path);
    
end

% Generate visualizations
if successful_files > 0 && options.visualize
    vis_dir = ensure_dir(fullfile(output_dir, 'visualizations'));
    labels = arrayfun(@(i) sprintf('motion_%d', i), 1:length(unaligned_paths), 'UniformOutput', false);
    vis_params = {'Spacing', 1.0, 'FPS', 15, 'SkipRate', 2};
    
    visualize_motions(unaligned_paths, fullfile(vis_dir, '01_unaligned.gif'), ...
        'Labels', labels, 'Title', 'Unaligned Motions', vis_params{:});
    visualize_motions(aligned_paths, fullfile(vis_dir, '02_aligned.gif'), ...
        'Labels', labels, 'Title', 'Aligned Motions', vis_params{:});
    if exist('mean_path', 'var')
        visualize_motions({mean_path}, fullfile(vis_dir, '03_mean.gif'), ...
            'Labels', {'mean'}, 'Title', 'Mean Motion', vis_params{:});
    end
end

fprintf('Results saved to: %s\n', output_dir);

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


