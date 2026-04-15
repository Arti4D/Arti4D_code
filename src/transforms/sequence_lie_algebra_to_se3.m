function p = sequence_lie_algebra_to_se3(h)
% Converts lie algebra (axis angles + location) into Lie group (4 x 4) matrix
% Input:
% - h a sequence in the form of (6 x n_joints) \times n_frames) (axis rots + % positions)
%
% Output
% - p: cell(1, n_joints); Each cell (joint) is a sequnce of 4 x 4 \times n_frames ( LIE group rep)

n_joints = size(h, 2);
n_frames = size(h, 3);
p = cell(1, n_joints);

V = zeros (4, 4, n_frames);

for i=1:n_joints
   
    for t = 1:n_frames        
        v = squeeze(h(:, i, t));  % the 6D vector        
        V(:,:, t) = lie_algebra_to_SE3(v);  % 4 x 4 transformation matrix        
    end
    
    p{i} = V;    
end

