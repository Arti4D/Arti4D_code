function saveSequence(seq, out_fname)
%
% Saving an SMPLX sequence to a mat file in universal format
%
% Input (universal format):
%   seq.poses:  [n_frames x (3*n_joints)]
%   seq.joints: [n_frames x 3 x n_joints]
%   seq.trans:  [n_frames x 3]
%   seq.betas:  [10 x 1] or [n_frames x 10]
%
% Output (universal format - no transposition):
%   poses:  [n_frames x (3*n_joints)]
%   joints: [n_frames x 3 x n_joints]
%   trans:  [n_frames x 3]
%   betas:  [1 x 10] or [10 x 1] (shape parameters)

% Extract fields (make joints and timestamp optional)
fname     = seq.fname;
trans     = seq.trans;      % Keep as [n_frames x 3]
poses     = seq.poses;      % Keep as [n_frames x (3*n_joints)]
if isfield(seq, 'joints')
    joints    = seq.joints;     % Keep as [n_frames x 3 x n_joints]
else
    joints = [];  % Optional field
end
betas     = seq.betas;      % Shape parameters
if isfield(seq, 'timestamp')
    timestamp = seq.timestamp;
else
    timestamp = now;  % Default timestamp
end

% Preserve model_type and gender if they exist (critical for visualization)
vars_to_save = {'fname', 'betas', 'poses', 'trans', 'timestamp'};
if ~isempty(joints)
    vars_to_save{end+1} = 'joints';
end

if isfield(seq, 'model_type')
    model_type = seq.model_type; % Extract from struct for eval
    vars_to_save{end+1} = 'model_type';
end

if isfield(seq, 'gender')
    gender = seq.gender;
    vars_to_save{end+1} = 'gender';
end

% Build save command dynamically
save_cmd = sprintf('save(''%s''', out_fname);
for v = 1:length(vars_to_save)
    save_cmd = sprintf('%s, ''%s''', save_cmd, vars_to_save{v});
end
save_cmd = [save_cmd, ')'];
eval(save_cmd);