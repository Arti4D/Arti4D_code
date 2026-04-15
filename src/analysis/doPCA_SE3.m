function [eigenvals, eigenvects] = doPCA_SE3(S_mu, Reg_S, nModes)
%
% Computes shooting vectors and then performs PCA on the shooting vectors
% Each eigenvector eigenvects(:, i) is a shooting vector
% It is of size m x n_actions  where m = 6 x n_frames x n_joints
%
% Inputs:
%   S_mu - Mean SE(3) sequence
%   Reg_S - Registered SE(3) sequences
%   nModes - Number of PCA modes
%

if nargin < 3
    nModes = 10;
end

V = get_SE3_action_shooting_vectors(S_mu, Reg_S);
[eigenvals, eigenvects] = doPCA(V, nModes);