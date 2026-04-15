function end_point = SE3_shoot_vector(start_point, direction)
%
% Takes a start point in the form of 
%
% Input:
% * start_point - array of n_joints array. Each cell is of size 4 x 4 x
% * n_frames, the trajectory in SE3 of each joint
% * direction - a vector of 6 x n_frames x n_joints
%
% Output:
% * end_point - array of n_joints array (same format as start_point). Each cell is of size 4 x 4 x
% * n_frames, the trajectory in SE3 of each joint


end_point = start_point;

n_joints = numel(start_point);
n_frames = size(start_point{1}, 3);

V = reshape(direction, 6, n_frames, n_joints);

for i=1:n_joints
   
   for t=1:n_frames
       d = squeeze(V(:, t, i));
       end_point{i}(:,:, t) = exp_map_se3(start_point{i}(:,:, t), d);
   end
    
end