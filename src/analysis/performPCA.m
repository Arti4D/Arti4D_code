function [eigenValues, eigenVects] = performPCA(H, H_mu, nModes)

if nargin < 3
    nModes = 10;
end

X = [];
n = numel(H);
mu = H_mu(:);

nModes = min(nModes, n);

for i=1:n
    X = [X, (H{i}(:)- mu)];
end

[eigenValues, eigenVects] = doPCA(X, nModes);


