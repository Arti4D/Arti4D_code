function [Epost_srvf, Epost, Epre, Epre_srvf, p1_new, p2_new, gam ] = ...
    se3_warp_trajectory(p1, p2, joints_hierarchy)
% Aligns p2 onto p1
%
% p1 and p2 are two trajectories on se(3)x se(3)x se(3)..x se(3). 
% Each trajectory is a cell of K elements
% - p1{k}  is the trajectory of the k-th joint - 4 x 4 x n_samples
% - length(p1) is the number of joints
%
% joints_hierarchy - the hierarchy of the joints. Default: flat (i.e., all joints at the same level)
% It is a cell array where each cell is the list of joints at that level
%

% Output 
% Epost_srvf - distance post warping in srvf space
% Epost  - distance post warping in opriginal space
% Epre   - distance pre-warping
% p1_new - p1 temporally warped se(3)x se(3)x se(3)..x se(3)
% p2_new - p2 temporally warped se(3)x se(3)x se(3)..x se(3)
% gam    - the computed diffeo for warping p2 onto p1

njoints = length(p1);
if nargin < 3
    joints_hierarchy = cell(1,1);
    joints_hierarchy{1} = 1:njoints;
end

% Map the input trajectories to SRVF - h1 is of size (njoints*6) * nframes
[h1, start_point1] = Combine_joint_seq_H(p1);  % SRVF representation
[h2, start_point2] = Combine_joint_seq_H(p2);  % SRVF representation

% Optimal alignment computed in SRVF space
nlevels = numel(joints_hierarchy);
gam     = cell(nlevels, 1);
h2_new = h2;
p2_new = p2;
for l=1:nlevels
    
    % let's get the joints that correspond to this level
    joints_idx = joints_hierarchy{l};
    j_h1 = getJoints(h1, joints_idx);
    j_h2 = getJoints(h2_new, joints_idx);
    
    gam{l} = DynamicProgrammingQ(j_h1, j_h2, 0, 0);

    % warp the trajectory of each joint of this level and subsequent levels
    % only
    joints_to_warp = joints_idx;
    
%     for s=l+1:nlevels
%         joints_to_warp = [joints_to_warp joints_hierarchy{s}];
%     end
%     
    for k = joints_to_warp, %1:njoints
        % it is applied to Lie group (4x4 matrices) in the original space
        %
        p2_new{k} = warp_with_gamma(p2_new{k}, gam{l});   
    end
    
    h2_new = Combine_joint_seq_H(p2_new);  % the new SRVF rep of the registered 2nd surface
end

% Distance in SRVF after registration
Epost_srvf  = distance_srvf_se3(h1, h2_new);

% Distance in SRVF before registration
Epre_srvf = distance_srvf_se3(h1, h2);
 
% Distance in original space after registration
params.doTranslation = 1;
params.doRotation    = 1;

[~, ~, h_p1] = SE3Trajectory2LieAlgebraTrajectory(p1);  %% check this one
[~, ~, h_p2] = SE3Trajectory2LieAlgebraTrajectory(p2);   %% Check this one
[~, ~, h_p2_new] = SE3Trajectory2LieAlgebraTrajectory(p2_new); %% Check this one

% Distance in the original space after registration
Epost   = distance_srvf_se3(h_p1, h_p2_new );

% Distance in original space w/o registration
Epre    = distance_srvf_se3( h_p1, h_p2);

p1_new = p1;

end