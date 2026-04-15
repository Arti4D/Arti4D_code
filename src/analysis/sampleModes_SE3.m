function modes = sampleModes_SE3(PCA_struct, params)
% Sampling from PCA in SE3 
%
% Generates random animations from the pose and shape stat models
% The eigenvectors are shooting vectors onthe tangent space to SE3 at the
% mean
% 
% returns the sampled shapes in SE3
% % output is a 2D cell array of size n_modes x n_samples(along each mode)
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

for i=1:n_modes
    
    alpha =  sqrt(PCA_struct.eigenvals(i)) * linspace(-abs(params.range), abs(params.range),  params.n_samples); 
    
    for j=1:params.n_samples
        % shoot a vector from mu in the direction of PCA_struct.eigenvects{i}
        start_point = PCA_struct.mu;
        direction   = alpha(j) * PCA_struct.eigenvects(:, i);
        
        % Map the shooting vector back to SE(3)
        modes{i, j} = SE3_shoot_vector(start_point, direction);       
    end
    
end



