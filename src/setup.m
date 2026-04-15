%% Setup Script for Motion Analysis
% This script sets up the environment for running motion analysis
% This is a standalone version that works independently

function setup()
    % Get current directory
    current_dir = pwd;
    
    % Determine project root (MotionAnalysis folder)
    if contains(current_dir, 'src')
        project_root = fileparts(current_dir);  % Parent of src is MotionAnalysis
    else
        project_root = current_dir;  % We're already in MotionAnalysis
    end
    
    % Add all necessary paths
    paths_to_add = {
        fullfile(project_root, 'src'),
        fullfile(project_root, 'src', 'analysis'),
        fullfile(project_root, 'src', 'io'),
        fullfile(project_root, 'src', 'preprocessing'),
        fullfile(project_root, 'src', 'transforms'),
        fullfile(project_root, 'src', 'visualization'),
        fullfile(project_root, 'src', 'lib'),
        fullfile(project_root, 'src', 'lib', 'se3_tools'),
        fullfile(project_root, 'src', 'lib', 'srvf_tools')
    };
    
    for i = 1:length(paths_to_add)
        if exist(paths_to_add{i}, 'dir')
            addpath(paths_to_add{i});
        end
    end
    
    % Create necessary directories
    dirs_to_create = {
        fullfile(project_root, 'data'),
        fullfile(project_root, 'experiments'),
        fullfile(project_root, 'models'),
        fullfile(project_root, 'models', 'smplx')
    };
    
    for i = 1:length(dirs_to_create)
        if ~exist(dirs_to_create{i}, 'dir')
            mkdir(dirs_to_create{i});
        end
    end
    
    % Check and auto-compile MEX files
    srvf_tools_dir = fullfile(project_root, 'src', 'lib', 'srvf_tools');
    c_source = fullfile(srvf_tools_dir, 'DynamicProgrammingQ_fixed.c');
    
    % Determine platform-specific MEX extension
    if ispc
        mex_ext = '.mexw64';  % Windows 64-bit
    elseif ismac
        mex_ext = '.mexmaci64';  % macOS Intel 64-bit
    elseif isunix
        mex_ext = '.mexa64';  % Linux 64-bit
    else
        mex_ext = '.mex';  % Generic fallback
    end
    
    mex_file = fullfile(srvf_tools_dir, ['DynamicProgrammingQ' mex_ext]);
    
    if ~exist(mex_file, 'file') && exist(c_source, 'file')
        % Try to auto-compile
        try
            original_dir = pwd;
            cd(srvf_tools_dir);
            mex('DynamicProgrammingQ_fixed.c', '-output', ['DynamicProgrammingQ' mex_ext]);
            cd(original_dir);
        catch ME
            cd(original_dir);
            warning('MEX compilation failed: %s. Please compile manually.', ME.message);
        end
    end
end
