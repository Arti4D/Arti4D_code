function preprocess_DFaust(input_dir, output_dir, options)
%% Preprocess DFaust Dataset: Reorganize from Subject-Based to Action-Based Structure
% This function reorganizes DFaust dataset from:
%   data/DFaust/
%     ├── 50004/
%     │   ├── 50004_jumping_jacks_stageii.npz
%     │   └── 50004_chicken_wings_stageii.npz
%     └── 50007/
%         ├── 50007_jumping_jacks_stageii.npz
%         └── 50007_chicken_wings_stageii.npz
%
% To:
%   data/DFaust_organized/
%     ├── jumping_jacks/
%     │   ├── 50004_jumping_jacks_stageii.npz
%     │   └── 50007_jumping_jacks_stageii.npz
%     └── chicken_wings/
%         ├── 50004_chicken_wings_stageii.npz
%         └── 50007_chicken_wings_stageii.npz
%
% Inputs:
%   input_dir - Input directory with subject-based structure (e.g., 'data/DFaust_test')
%   output_dir - Output directory for action-based structure (default: input_dir + '_organized')
%   options - Struct with optional parameters (optional):
%     .file_pattern - Pattern to match files (default: '*_stageii.npz')
%     .copy_files - Copy files instead of moving (default: true)
%     .create_symlinks - Create symbolic links instead of copying (default: false)
%
% Example:
%   % Basic usage
%   preprocess_DFaust('data/DFaust_test');
%   
%   % With custom output directory
%   preprocess_DFaust('data/DFaust_test', 'data/DFaust_by_action');
%   
%   % Move files instead of copying
%   preprocess_DFaust('data/DFaust_test', 'data/DFaust_by_action', ...
%       struct('copy_files', false));

if nargin < 2 || isempty(output_dir)
    output_dir = [input_dir '_organized'];
end
if nargin < 3, options = struct(); end
if ~isfield(options, 'file_pattern'), options.file_pattern = '*_stageii.npz'; end
if ~isfield(options, 'copy_files'), options.copy_files = true; end
if ~isfield(options, 'create_symlinks'), options.create_symlinks = false; end

% Check input directory
if ~exist(input_dir, 'dir')
    error('Input directory not found: %s', input_dir);
end

% Find all subject directories
subject_dirs = dir(input_dir);
subject_dirs = subject_dirs([subject_dirs.isdir] & ~ismember({subject_dirs.name}, {'.', '..'}));

% Collect all files and organize by action
action_files = containers.Map();
total_files = 0;

for subj_idx = 1:length(subject_dirs)
    subject_dir = fullfile(input_dir, subject_dirs(subj_idx).name);
    files = dir(fullfile(subject_dir, options.file_pattern));
    
    for file_idx = 1:length(files)
        file_path = fullfile(files(file_idx).folder, files(file_idx).name);
        [~, filename, ~] = fileparts(file_path);
        
        % Extract action name: {subject}_{action}_stageii -> {action}
        parts = strsplit(filename, '_');
        if length(parts) >= 2
            action_name = strjoin(parts(2:end-1), '_');
            
            if ~isKey(action_files, action_name)
                action_files(action_name) = {};
            end
            file_list = action_files(action_name);
            file_list{end+1} = file_path;
            action_files(action_name) = file_list;
            total_files = total_files + 1;
        end
    end
end

% Create action directories and copy/move files
action_names = keys(action_files);
successful_files = 0;
failed_files = 0;

for action_idx = 1:length(action_names)
    action_name = action_names{action_idx};
    files = action_files(action_name);
    action_dir = ensure_dir(fullfile(output_dir, action_name));
    
    for file_idx = 1:length(files)
        source_path = files{file_idx};
        [~, filename, ext] = fileparts(source_path);
        dest_path = fullfile(action_dir, [filename ext]);
        
        try
            if options.create_symlinks
                create_symlink(source_path, dest_path);
            elseif options.copy_files
                copyfile(source_path, dest_path);
            else
                movefile(source_path, dest_path);
            end
            successful_files = successful_files + 1;
        catch ME
            failed_files = failed_files + 1;
            fprintf('Failed: %s - %s\n', filename, ME.message);
        end
    end
end

fprintf('Complete: %d/%d files processed\n', successful_files, total_files);
fprintf('Results saved to: %s\n', output_dir);

end

function dir_path = ensure_dir(dir_path)
    if ~exist(dir_path, 'dir'), mkdir(dir_path); end
end

function create_symlink(source_path, dest_path)
    if ispc
        [status, ~] = system(sprintf('mklink "%s" "%s"', dest_path, source_path));
        if status ~= 0
            copyfile(source_path, dest_path);
        end
    else
        if exist(dest_path, 'file'), delete(dest_path); end
        system(sprintf('ln -s "%s" "%s"', source_path, dest_path));
    end
end
