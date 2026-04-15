function results = run_complete_analysis(input_dir, options)
%% Complete Analysis Pipeline: Co-registration → PCA → Synthesis
% This function:
% 1. Co-registers all motions in input directory(ies) (iterative alignment to mean)
% 2. Computes PCA statistics from co-registered motions
% 3. Generates synthesized motions from the PCA model
%
% Inputs:
%   input_dir      - Directory or cell array of directories containing motion files
%                    (.npz, .npy, or .mat). Can be:
%                    - Single directory: 'data/DFaust/chicken_wings'
%                    - Multiple directories: {'data/DFaust/chicken_wings', 'data/DFaust/jumping_jacks'}
%   options        - Struct with optional parameters (optional):
%     .target_frames    - Target frame count for resampling (default: 200)
%     .n_pca_modes      - Number of PCA modes to compute (default: 10)
%     .n_synthesis       - Number of synthesized motions to generate (default: 10)
%     .sigma_range      - Standard deviation range for synthesis (default: 1.5)
%     .visualize        - Generate visualizations (default: true)
%     .skip_alignment   - Skip alignment step if already done (default: false)
%     .skip_pca         - Skip PCA step if already done (default: false)
%     .skip_synthesis   - Skip synthesis step (default: false)
%     .alignment_output_dir - Use existing alignment output (if skip_alignment=true)
%     .pca_output_dir   - Use existing PCA output (if skip_pca=true)
%
% Outputs:
%   results        - Struct containing paths to all output directories:
%     .alignment_dir - Path to batch alignment output
%                      Contains: results/unaligned/, results/aligned/, results/mean_motion.mat,
%                      visualizations/ (01_unaligned.gif, 02_aligned.gif, 03_mean.gif)
%     .pca_dir       - Path to PCA output
%                      Contains: Statistics/mean/, Statistics/PCA_shape.mat, Statistics/PCA_pose.mat,
%                      Statistics/modes/, visualizations/ (mean and mode visualizations)
%     .synthesis_dir - Path to synthesis output
%                      Contains: synthesized_motions/, visualizations/ (individual motion GIFs)
%
% Example:
%   % Basic usage: Complete pipeline for one action
%   input_dir = 'data/DFaust/chicken_wings';
%   results = run_complete_analysis(input_dir);
%
%   % Multiple actions with co-registration (iterative alignment to mean)
%   input_dirs = {'data/DFaust/chicken_wings', 'data/DFaust/jumping_jacks'};
%   results = run_complete_analysis(input_dirs, ...
%       struct('n_pca_modes', 15, 'n_synthesis', 20, 'sigma_range', 2.0));
%
%   % Specify file pattern (optional - defaults to both *.npz and *.npy)
%   input_dirs = {'data/Animal_motion/Walking', 'data/Animal_motion/Running'};
%   results = run_complete_analysis(input_dirs, ...
%       struct('target_frames', 96, 'file_pattern', '*.npy', 'n_pca_modes', 10));
%
%   % Skip synthesis (only alignment + PCA)
%   results = run_complete_analysis(input_dir, ...
%       struct('skip_synthesis', true));
%
%   % Resume from existing PCA results
%   results = run_complete_analysis(input_dir, ...
%       struct('skip_alignment', true, 'skip_pca', true, ...
%              'pca_output_dir', 'experiments/run_20260119_235306_pca'));

% Auto-setup: add paths and initialize environment
if ~exist('setup', 'file') || isempty(which('setup'))
    addpath('src');
end
if exist('setup', 'file')
    setup();
end

if nargin < 2, options = struct(); end

% Set default options
if ~isfield(options, 'target_frames'), options.target_frames = 200; end
if ~isfield(options, 'n_pca_modes'), options.n_pca_modes = 10; end
if ~isfield(options, 'n_synthesis'), options.n_synthesis = 10; end
if ~isfield(options, 'sigma_range'), options.sigma_range = 1.5; end
if ~isfield(options, 'visualize'), options.visualize = true; end
if ~isfield(options, 'skip_alignment'), options.skip_alignment = false; end
if ~isfield(options, 'skip_pca'), options.skip_pca = false; end
if ~isfield(options, 'skip_synthesis'), options.skip_synthesis = false; end

fprintf('\n========================================\n');
fprintf('Complete Analysis Pipeline\n');
fprintf('========================================\n');

results = struct();

% Step 1: Batch Alignment (Co-registration)
if ~options.skip_alignment
    fprintf('\n[Step 1/3] Co-registration\n');
    fprintf('----------------------------------------\n');
    fprintf('Input: %s\n', format_input_dir(input_dir));
    fprintf('Mode: Co-registration (iterative alignment to mean)\n');
    
    alignment_options = struct();
    alignment_options.target_frames = options.target_frames;
    alignment_options.visualize = options.visualize;
    if isfield(options, 'file_pattern')
        alignment_options.file_pattern = options.file_pattern;
    end
    
    results.alignment_dir = run_batch_alignment(input_dir, [], alignment_options);
    fprintf('✓ Alignment complete: %s\n', results.alignment_dir);
else
    if isfield(options, 'alignment_output_dir') && ~isempty(options.alignment_output_dir)
        results.alignment_dir = options.alignment_output_dir;
    else
        error('skip_alignment=true but alignment_output_dir not provided');
    end
    fprintf('\n[Step 1/3] Batch Alignment (skipped)\n');
    fprintf('Using existing: %s\n', results.alignment_dir);
end

% Step 2: PCA
if ~options.skip_pca
    fprintf('\n[Step 2/3] PCA Statistical Modeling\n');
    fprintf('----------------------------------------\n');
    fprintf('Input: %s\n', results.alignment_dir);
    
    pca_options = struct();
    pca_options.n_pca_modes = options.n_pca_modes;
    pca_options.visualize = options.visualize;
    
    results.pca_dir = run_pca(results.alignment_dir, [], pca_options);
    fprintf('✓ PCA complete: %s\n', results.pca_dir);
else
    if isfield(options, 'pca_output_dir') && ~isempty(options.pca_output_dir)
        results.pca_dir = options.pca_output_dir;
    else
        error('skip_pca=true but pca_output_dir not provided');
    end
    fprintf('\n[Step 2/3] PCA Statistical Modeling (skipped)\n');
    fprintf('Using existing: %s\n', results.pca_dir);
end

% Step 3: Synthesis
if ~options.skip_synthesis
    fprintf('\n[Step 3/3] Motion Synthesis\n');
    fprintf('----------------------------------------\n');
    fprintf('Input: %s\n', results.pca_dir);
    fprintf('Samples: %d\n', options.n_synthesis);
    
    synthesis_options = struct();
    synthesis_options.n_modes = options.n_pca_modes;
    synthesis_options.sigma_range = options.sigma_range;
    synthesis_options.visualize = options.visualize;
    
    results.synthesis_dir = run_synthesis(results.pca_dir, options.n_synthesis, synthesis_options);
    fprintf('✓ Synthesis complete: %s\n', results.synthesis_dir);
else
    fprintf('\n[Step 3/3] Motion Synthesis (skipped)\n');
    results.synthesis_dir = [];
end

fprintf('\n========================================\n');
fprintf('Pipeline Complete!\n');
fprintf('========================================\n');
fprintf('Results:\n');
fprintf('  - Alignment: %s\n', results.alignment_dir);
fprintf('  - PCA:       %s\n', results.pca_dir);
if ~isempty(results.synthesis_dir)
    fprintf('  - Synthesis: %s\n', results.synthesis_dir);
end

end

function str = format_input_dir(input_dir)
    if ischar(input_dir) || isstring(input_dir)
        str = char(input_dir);
    elseif iscell(input_dir)
        str = sprintf('{%s}', strjoin(input_dir, ', '));
    else
        str = 'unknown';
    end
end
