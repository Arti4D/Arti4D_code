function success = visualize_motions(motion_paths, output_path, varargin)
% VISUALIZE_MOTIONS Call Python visualization directly from MATLAB
%
% Syntax:
%   success = visualize_motions(motion_paths, output_path)
%   success = visualize_motions(motion_paths, output_path, 'Name', Value, ...)
%
% Inputs:
%   motion_paths - Cell array of motion file paths (.mat or .npz)
%   output_path  - Output GIF path
%
% Optional Name-Value Pairs:
%   'Labels'     - Cell array of labels for color assignment (default: auto from filename)
%   'Layout'     - 'horizontal' or 'grid' (default: 'horizontal')
%   'Spacing'    - Spacing between motions (default: 1.2)
%   'FPS'        - Frames per second (default: 15)
%   'SkipRate'   - Render every Nth frame (default: 2)
%   'Title'      - Title for console output (default: '')
%   'Fields'     - Cell array of field names to extract from .mat files (default: {})
%
% Output:
%   success - Boolean indicating success
%
% Example:
%   % Visualize raw motions
%   motion_paths = {
%       'data/DFaust_test/50004/50004_jumping_jacks_stageii.npz'
%       'data/DFaust_test/50007/50007_jumping_jacks_stageii.npz'
%       'data/DFaust_test/50009/50009_jumping_jacks_stageii.npz'
%   };
%   visualize_motions(motion_paths, 'visualizations/raw_motions.gif', ...
%       'Labels', {'raw', 'raw', 'raw'}, ...
%       'Title', 'Raw Input Motions', ...
%       'FPS', 15);
%
% See also: process_manifest

    % Parse optional arguments
    p = inputParser;
    addParameter(p, 'Labels', {}, @iscell);
    addParameter(p, 'Layout', 'horizontal', @ischar);
    addParameter(p, 'Spacing', 1.2, @isnumeric);
    addParameter(p, 'FPS', 15, @isnumeric);
    addParameter(p, 'SkipRate', 2, @isnumeric);
    addParameter(p, 'Title', '', @ischar);
    addParameter(p, 'Fields', {}, @iscell);
    parse(p, varargin{:});
    
    % Get project root (MotionAnalysis directory)
    script_path = fileparts(mfilename('fullpath'));
    project_root = fullfile(script_path, '..', '..');
    project_root = char(java.io.File(project_root).getCanonicalPath());
    
    % Find Python visualize.py script
    python_script = fullfile(project_root, 'visualize.py');
    if ~exist(python_script, 'file')
        error('visualize_motions:FileNotFound', 'Python script not found: %s', python_script);
    end
    
    % Find Python executable (prefer venv in project directory)
    venv_python = fullfile(project_root, 'venv', 'bin', 'python');
    if ispc
        venv_python = fullfile(project_root, 'venv', 'Scripts', 'python.exe');
    end
    
    if exist(venv_python, 'file')
        python_exe = venv_python;
    else
        python_exe = 'python';  % Fallback to system Python
    end
    
    % Build command
    cmd = sprintf('"%s" "%s"', python_exe, python_script);
    
    % Add motion paths
    cmd = [cmd ' --motions'];
    for i = 1:length(motion_paths)
        % Convert to relative path if needed
        motion_path = motion_paths{i};
        if ~isAbsolutePath(motion_path)
            motion_path = fullfile(project_root, motion_path);
        end
        cmd = sprintf('%s "%s"', cmd, motion_path);
    end
    
    % Add fields if provided
    if ~isempty(p.Results.Fields)
        cmd = [cmd ' --fields'];
        for i = 1:length(p.Results.Fields)
            cmd = sprintf('%s %s', cmd, p.Results.Fields{i});
        end
    end
    
    % Add output path
    if ~isAbsolutePath(output_path)
        output_path = fullfile(project_root, output_path);
    end
    cmd = sprintf('%s --output "%s"', cmd, output_path);
    
    % Add labels if provided and count matches motions
    if ~isempty(p.Results.Labels) && length(p.Results.Labels) == length(motion_paths)
        cmd = [cmd ' --labels'];
        for i = 1:length(p.Results.Labels)
            cmd = sprintf('%s %s', cmd, p.Results.Labels{i});
        end
    end
    
    % Add optional parameters
    cmd = sprintf('%s --layout %s', cmd, p.Results.Layout);
    cmd = sprintf('%s --spacing %.2f', cmd, p.Results.Spacing);
    cmd = sprintf('%s --fps %d', cmd, p.Results.FPS);
    cmd = sprintf('%s --skip-rate %d', cmd, p.Results.SkipRate);
    
    if ~isempty(p.Results.Title)
        cmd = sprintf('%s --title "%s"', cmd, p.Results.Title);
    end
    
    % Execute Python script
    [status, output] = system(cmd);
    
    % Check status
    success = (status == 0);
    if ~success
        warning('visualize_motions:PythonError', 'Python visualization failed with status %d: %s', status, output);
    end
end

function result = isAbsolutePath(path_str)
    % Check if path is absolute
    if ispc
        % Windows: starts with drive letter (e.g., C:\)
        result = ~isempty(regexp(path_str, '^[A-Za-z]:\\', 'once'));
    else
        % Unix/Mac: starts with /
        result = startsWith(path_str, '/');
    end
end

