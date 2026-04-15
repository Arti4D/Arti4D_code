function [S_mu, Reg_S, gam] = se3_sequence_mean(S, stat_params)
% 
% It is implemented following the function main.m in \SRVF\se3\SE3_SRVF_toolbox
%
% S is a 1 x N cell which contains N sequences of surfaces
%    S{i} is represented in SE3, i.e.,it is a cell of n_joints elements -
%    each element is of size 4 x 4 x n_frames (the trajectory of each
%    joint)
%
% ITER - max number of iterations if no convergence criterion is met
%%

if nargin < 2 || ~isfield(stat_params, 'ITER')
    stat_params.ITER = 10;
end

if nargin < 2 || ~isfield(stat_params, 'joints_hierarchy')
    error('se3_sequence_mean requires stat_params with field joints_hierarchy.');
end

n_surfaces = length(S);
S_mu  = S{randi(n_surfaces, 1)};             % initialize - H is correct
Reg_S = S;  % cell(1, n_surfaces);

gam   = cell(1, n_surfaces);
K     = length(S{1});                        % No. of joints

%% This step registers a set of joints in a non hierarchical manner
for i = 1:stat_params.ITER
    parfor j = 1:n_surfaces
        [~, ~, ~, ~,  ~, Reg_S{j}, gam{j}] = ...
                se3_warp_trajectory(S_mu, Reg_S{j}, stat_params.joints_hierarchy);
    end
     
    S_mu   = unwarped_sequence_mean(Reg_S); % as a 4x4 seq of matrices    
end

%% Let's now register all the original sequences to S_mu
parfor j = 1:n_surfaces
    [~, ~, ~, ~,  ~, Reg_S{j}, gam{j}] = ...
            se3_warp_trajectory(S_mu, S{j}, stat_params.joints_hierarchy);
end

end