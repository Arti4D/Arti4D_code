function  [eigenValues, eigenVects] = doPCA(X, nModes)
%
% Input
% - X: d x n_samples - input data
% - nModes: number of PCA modes to compute
%
if nargin < 2
    nModes = 10;
end

[dim, n] = size(X); % dimension 
nModes = min(nModes, n);

if n<dim,
    S = X' * X;
    [V D] = eigs(double(S), nModes);
    eigenVects = X * V;
    eigenValues = diag(D) / (n - 1);
else
    % Covariance matrix
    C = X * X' / (n-1);
    
    % SVD decomposition
    [eigenVects, D] = eigs(C, nModes);
    eigenValues = diag(D);
end

% normalizing the eigenvectors
for i=1:size(eigenVects, 2),
    eigenVects(:, i) = eigenVects(:, i)  / norm(eigenVects(:, i) );
end