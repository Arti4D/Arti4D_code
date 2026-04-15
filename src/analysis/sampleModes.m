function modes = sampleModes(PCA_struct, params)
% Sampling from a PCA in Euclidean Space
% output is a 2D cell array of size n_modes x n_samples(along each mode)
% 
if nargin < 2
   params.n_samples = 3; % 
   params.range = 1.0; % i.e., one standard deviation 
end

if ~isfield(params, 'range')
   params.range = 1.0; % i.e., one standard deviation 
end

if ~isfield(params, 'n_samples')
   params.n_samples = 10; % i.e., one standard deviation 
end

if ~isfield(params, 'n_modes')
    PCA_struct.n_modes = numel(PCA_struct.eigenvals);
end

n_modes = min(PCA_struct.n_modes, numel(PCA_struct.eigenvals));

modes = cell(n_modes, params.n_samples);

% Ensure mu and eigenvects have compatible dimensions
mu_size = size(PCA_struct.mu);
if iscell(PCA_struct.eigenvects) && ~isempty(PCA_struct.eigenvects)
    % Cell array format
    eigenvect_size = size(PCA_struct.eigenvects{1});
    % Handle case where eigenvect might be [n_betas x n_frames] but we need [n_betas x 1]
    if length(eigenvect_size) == 2 && eigenvect_size(2) > 1
        % Extract first column (static beta component)
        n_betas = eigenvect_size(1);
    else
        n_betas = eigenvect_size(1);
    end
else
    % Matrix format
    eigenvect_size = size(PCA_struct.eigenvects);
    n_betas = eigenvect_size(1);
end

% Ensure mu is [n_betas x 1] (static)
if length(mu_size) == 2 && mu_size(2) > 1
    % mu is [n_betas x n_frames], extract mean or first frame
    mu_static = PCA_struct.mu(:, 1);  % Use first frame as static
else
    mu_static = PCA_struct.mu(:);  % Ensure column vector
end

% Ensure mu_static has correct size
if length(mu_static) ~= n_betas
    % Try to extract first n_betas elements
    if length(mu_static) > n_betas
        mu_static = mu_static(1:n_betas);
    else
        % Pad with zeros
        mu_static = [mu_static; zeros(n_betas - length(mu_static), 1)];
    end
end

for i=1:n_modes
    
    alpha =  sqrt(PCA_struct.eigenvals(i)) * linspace(-abs(params.range), abs(params.range),  params.n_samples); 
    
    for j=1:params.n_samples
        if iscell(PCA_struct.eigenvects)
            eigenvect_i = PCA_struct.eigenvects{i};
            % Extract first column if eigenvect is [n_betas x n_frames]
            if size(eigenvect_i, 2) > 1
                eigenvect_i = eigenvect_i(:, 1);
            end
            % Ensure correct size
            if length(eigenvect_i) ~= n_betas
                if length(eigenvect_i) > n_betas
                    eigenvect_i = eigenvect_i(1:n_betas);
                else
                    eigenvect_i = [eigenvect_i; zeros(n_betas - length(eigenvect_i), 1)];
                end
            end
        else
            eigenvect_i = PCA_struct.eigenvects(:, i);
            % Ensure correct size
            if length(eigenvect_i) ~= n_betas
                if length(eigenvect_i) > n_betas
                    eigenvect_i = eigenvect_i(1:n_betas);
                else
                    eigenvect_i = [eigenvect_i; zeros(n_betas - length(eigenvect_i), 1)];
                end
            end
        end
        modes{i, j} = mu_static + alpha(j) * eigenvect_i;
    end
    
end



