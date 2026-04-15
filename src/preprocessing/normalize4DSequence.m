function trajectory_normalized = normalize4DSequence(trajectory, params)
%
% Normalize the trajectories for translation and rotation
% Each joint is represented in SE3 
%
% By default, it will do the normalization
%%

if nargin < 2
    params.doTranslation = 1;
    params.doRotation    = 1;
end

n_frames = numel(trajectory.timestamp);
n_joints = numel(trajectory.poses);

root_joint = trajectory.poses{1};  % the root joint of the fist frame

%% Let's remove the global translation of the sequence
refPose = squeeze(root_joint(:,:, 1));  % the root joint of the first framce
if params.doTranslation == 0    
    refPose(1:3, 4) = zeros(3, 1);
end

if params.doRotation == 0
   refPose(1:3, 1:3) = eye(3);    
end

trajectory_normalized = trajectory;
R = refPose(1:3, 1:3);
T = refPose(1:3, 4);

O = [inv(R), -T; 0 0 0 1];


for j=1:1, %n_joints
    for i=1:n_frames,       
        % Remove global rotation and translation    
        trajectory_normalized.poses{j}(:, :, i) = ...
            O * squeeze(trajectory_normalized.poses{j}(:, :, i)); 
    end
end