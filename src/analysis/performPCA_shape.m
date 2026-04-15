function [eigenVectors, eigenValues] = performPCA_shape(surfaces, betas_mu, nModes)
%
% Performs PCA on the shape component of the sequences
%
% Input
% - surfaces: cell array of surfaces with .betas field
% - betas_mu : 10 \times n_frames (or 16 x n_frames)
% - nModes: number of PCA modes to compute
%

if nargin < 3,
    nModes = 10;
end

mu = betas_mu(:);
n_surfaces = numel(surfaces);


X = cell(1, n_surfaces);
for i=1:n_surfaces
    X{i} = surfaces{i}.betas;
end

[eigenValues, eigenVects] = performPCA(X, mu, nModes);

%% 2. Reshape the ouput to match the shape of the input
n_betas = size(betas_mu, 1);
eigenVectors = cell(1, min(nModes, size(eigenVects, 2)));

for i=1: min(nModes, size(eigenVects, 2))    
   eigenVectors {i} =  reshape(eigenVects(:, i), n_betas, []);
end


