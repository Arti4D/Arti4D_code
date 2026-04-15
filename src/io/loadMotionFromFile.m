function motion = loadMotionFromFile(file_path, options)
%% Load motion data directly from file path
% Supports .npz (SMPL-X) and .npy (SMAL) formats
%
% Inputs:
%   file_path - Full path to motion file (.npz or .npy)
%   options - Struct with optional parameters:
%     .target_frames - Target frame count for resampling (default: auto-detect)
%     .auto_resample - Auto resample to target_frames (default: true)
%     .fps - Frame rate (default: 30)
%
% Output:
%   motion - Motion struct with fields: trans, poses, betas, joints, etc.

if nargin < 2
    options = struct();
end

if ~isfield(options, 'fps')
    options.fps = 30;
end
if ~isfield(options, 'auto_resample')
    options.auto_resample = true;
end

if ~exist(file_path, 'file')
    error('Motion file not found: %s', file_path);
end

[~, ~, ext] = fileparts(file_path);
ext = lower(ext);

switch ext
    case '.npz'
        % SMPL-X format (NPZ)
        motion = loadMotionFromNPZ(file_path, options);
        
    case '.npy'
        % SMAL format (NPY)
        motion = loadMotionFromNPY(file_path, options);
        
    case '.mat'
        % MATLAB format
        motion = loadMotionFromMAT(file_path, options);
        
    otherwise
        error('Unsupported file format: %s (supported: .npz, .npy, .mat)', ext);
end

% Ensure joints field exists
if ~isfield(motion, 'joints') || isempty(motion.joints)
    N = size(motion.trans, 1);
    % Create dummy joints based on format
    if isfield(motion, 'model_type') && strcmp(motion.model_type, 'smal')
        motion.joints = zeros(N, 3, 35);  % SMAL has 35 joints
    else
        motion.joints = zeros(N, 3, 55);  % SMPL-X has 55 joints
    end
end

% Add timestamp if missing
if ~isfield(motion, 'timestamp')
    N = size(motion.trans, 1);
    motion.timestamp = (0:N-1) / options.fps;
end

% Add filename if missing
if ~isfield(motion, 'fname')
    [~, name, ~] = fileparts(file_path);
    motion.fname = name;
end

end

function motion = loadMotionFromNPZ(file_path, options)
    % Load NPZ file using Python
    current_script_dir = fileparts(mfilename('fullpath'));
    python_script = fullfile(current_script_dir, 'load_npz_to_mat.py');
    temp_mat_file = [tempname '.mat'];
    
    % Find Python executable (prefer venv in project directory)
    project_root = fullfile(current_script_dir, '..', '..');
    project_root = char(java.io.File(project_root).getCanonicalPath());
    venv_python = fullfile(project_root, 'venv', 'bin', 'python');
    if ispc
        venv_python = fullfile(project_root, 'venv', 'Scripts', 'python.exe');
    end
    
    if exist(venv_python, 'file')
        python_exe = venv_python;
    else
        python_exe = 'python';  % Fallback to system Python
    end
    
    python_cmd = sprintf('"%s" "%s" "%s" "%s"', python_exe, python_script, file_path, temp_mat_file);
    [status, result] = system(python_cmd);
    
    if status ~= 0
        error('Failed to load NPZ file: %s\nPython error: %s', file_path, result);
    end
    
    % Load temporary MAT file
    temp_data = load(temp_mat_file);
    
    % Convert to motion struct
    motion = struct();
    motion.trans = temp_data.trans;
    motion.poses = temp_data.poses;
    motion.betas = temp_data.betas;
    
    if isfield(temp_data, 'joints')
        motion.joints = temp_data.joints;
    end
    
    if isfield(temp_data, 'gender')
        motion.gender = temp_data.gender;
    else
        motion.gender = 'neutral';
    end
    
    motion.model_type = 'smplx';
    
    % Clean up
    if exist(temp_mat_file, 'file')
        delete(temp_mat_file);
    end
    
    % Resample if needed
    if options.auto_resample && isfield(options, 'target_frames')
        N = size(motion.trans, 1);
        if N ~= options.target_frames
            motion = resampleMotion(motion, options.target_frames, options.fps);
        end
    end
end

function motion = loadMotionFromNPY(file_path, options)
    % Load NPY file using Python
    current_script_dir = fileparts(mfilename('fullpath'));
    python_script = fullfile(current_script_dir, 'load_npy_to_mat.py');
    temp_mat_file = [tempname '.mat'];
    
    % Find Python executable (prefer venv in project directory)
    project_root = fullfile(current_script_dir, '..', '..');
    project_root = char(java.io.File(project_root).getCanonicalPath());
    venv_python = fullfile(project_root, 'venv', 'bin', 'python');
    if ispc
        venv_python = fullfile(project_root, 'venv', 'Scripts', 'python.exe');
    end
    
    if exist(venv_python, 'file')
        python_exe = venv_python;
    else
        python_exe = 'python';  % Fallback to system Python
    end
    
    python_cmd = sprintf('"%s" "%s" "%s" "%s"', python_exe, python_script, file_path, temp_mat_file);
    [status, result] = system(python_cmd);
    
    if status ~= 0
        error('Failed to load NPY file: %s\nPython error: %s', file_path, result);
    end
    
    % Load temporary MAT file
    temp_data = load(temp_mat_file);
    
    % Convert to motion struct (SMAL format)
    motion = struct();
    motion.trans = temp_data.trans;
    motion.poses = temp_data.poses;
    
    % Transpose betas if needed (SMAL format: (41, N) -> (N, 41))
    if size(temp_data.betas, 1) == 41
        motion.betas = temp_data.betas';
    else
        motion.betas = temp_data.betas;
    end
    
    if isfield(temp_data, 'joints')
        motion.joints = temp_data.joints;
    end
    
    motion.model_type = 'smal';
    
    % Clean up
    if exist(temp_mat_file, 'file')
        delete(temp_mat_file);
    end
    
    % Resample if needed
    if options.auto_resample && isfield(options, 'target_frames')
        N = size(motion.trans, 1);
        if N ~= options.target_frames
            motion = resampleMotion(motion, options.target_frames, options.fps);
        end
    end
end

function motion = loadMotionFromMAT(file_path, options)
    % Load MAT file directly
    data = load(file_path);
    
    % Try to find motion data in common field names
    if isfield(data, 'motion')
        motion = data.motion;
    elseif isfield(data, 'data') && isstruct(data.data)
        motion = data.data;
    else
        % Assume top-level fields are motion data
        motion = struct();
        if isfield(data, 'trans')
            motion.trans = data.trans;
        end
        if isfield(data, 'poses')
            motion.poses = data.poses;
        end
        if isfield(data, 'betas')
            motion.betas = data.betas;
        end
        if isfield(data, 'joints')
            motion.joints = data.joints;
        end
    end
    
    % Resample if needed
    if options.auto_resample && isfield(options, 'target_frames')
        N = size(motion.trans, 1);
        if N ~= options.target_frames
            motion = resampleMotion(motion, options.target_frames, options.fps);
        end
    end
end

function motion = resampleMotion(motion, target_frames, fps)
    % Resample motion to target frame count using simple interpolation
    N = size(motion.trans, 1);
    
    if N == target_frames
        return;  % No resampling needed
    end
    
    % Simple linear interpolation approach
    old_t = linspace(0, 1, N);
    new_t = linspace(0, 1, target_frames);
    
    % Resample translation
    motion.trans = interp1(old_t, motion.trans, new_t, 'pchip');
    
    % Resample poses
    motion.poses = interp1(old_t, motion.poses, new_t, 'pchip');
    
    % Betas should be constant (use first frame)
    beta_size = size(motion.betas);
    if min(beta_size) == 1
        % Static betas - replicate
        if beta_size(1) == 1
            motion.betas = repmat(motion.betas, target_frames, 1);
        else
            motion.betas = repmat(motion.betas', target_frames, 1);
        end
    elseif beta_size(2) == N
        % Time-varying betas [num_betas x N] - interpolate each beta
        num_betas = beta_size(1);
        betas_old = motion.betas;  % Save original
        motion.betas = zeros(num_betas, target_frames);
        for b = 1:num_betas
            motion.betas(b, :) = interp1(old_t, betas_old(b, :)', new_t, 'pchip')';
        end
    elseif beta_size(1) == N
        % Time-varying betas [N x num_betas] - interpolate each beta
        num_betas = beta_size(2);
        betas_old = motion.betas;  % Save original
        motion.betas = zeros(target_frames, num_betas);
        for b = 1:num_betas
            motion.betas(:, b) = interp1(old_t, betas_old(:, b), new_t, 'pchip');
        end
    else
        % Unknown format - use first frame's beta
        if beta_size(1) > beta_size(2)
            first_beta = motion.betas(1, :);
            motion.betas = repmat(first_beta, target_frames, 1);
        else
            first_beta = motion.betas(:, 1);
            motion.betas = repmat(first_beta, 1, target_frames);
        end
    end
    
    % Resample joints if available
    if isfield(motion, 'joints') && ~isempty(motion.joints)
        joints_size = size(motion.joints);
        if length(joints_size) == 3  % [N, 3, num_joints]
            num_joints = joints_size(3);
            joints_resampled = zeros(target_frames, 3, num_joints);
            for j = 1:num_joints
                for dim = 1:3
                    joints_resampled(:, dim, j) = interp1(old_t, motion.joints(:, dim, j), new_t, 'pchip');
                end
            end
            motion.joints = joints_resampled;
        end
    end
    
    % Update timestamp
    motion.timestamp = (0:target_frames-1) / fps;
end
