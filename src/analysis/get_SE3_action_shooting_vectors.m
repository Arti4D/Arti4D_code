function V = get_SE3_action_shooting_vectors(S_mu, Reg_S)
%
% Computes the shootinmg vectors from the ref action to each input sequence
% 
% Parameters
% S_mu - the reference action - a cell of n_joints elements. Each join is
% in SE3 (4 x 4 x n_frames
% 
% Reg_S - a set of actions that are temporally registered to S_mu
%  Reg_S{i} is of same format as of S_mu
%
% Output
% V - of size m x n_actions  where m = 6 x n_frames x n_joints

n_surfaces = length(Reg_S);  % number of surfaces
n_joints   = length(S_mu);	 % Number of joints

for j = 1:n_surfaces
    for k = 1:n_joints
        mu = S_mu{k};
        S  = Reg_S{j}{k};
        tmp(:,k) = get_se3_shooting_features_per_action(mu, S);
    end
    
    V(:,j) = tmp(:);
    
end

end