function [Dpost_srvf, Dpost, Dpre, Dpre_srvf, geod, gam, source_aligned, target_aligned ] = ...
    computeGeodesic(source, target, params)
%
% Compute the geodesic between the source and traget 4D sequences
% Input
% - source and target are in SE3 representation, i.e., a cell list of
% joints, each joint is 4 x 4 x T (where T is the number of frames)
%
% output:
% - Dpost_srvf - pairwise distance in srvf after warping
% - Dpost       - pairwise distance in the original space after warping
% - Dpre        - pairwise distance in original space before warping
% - Dpre_srvf  - Distance in SRVF before registration
% - geod        - The geodesic between the source and target
%

if ~isfield(params, 'n_levels')
    params.n_levels = 3;
end

%% Aligning
% the poses
[Dpost_srvf, Dpost, Dpre, Dpre_srvf,  ~, p2_new, gam] = ...
    se3_warp_trajectory(source.poses, target.poses, params.joints_hierarchy); %

% the betas
% the registered target
target_new = target;
target_new.poses = p2_new;

% **FIX**: Beta parameters should NOT be temporally warped - keep original shape
target_new.betas = target.betas;  % Keep original target shape parameters unchanged
%target_new.trans = Group_Action_by_Gamma_Coord(target.trans, gam{1});

%% The geodesic between the aligned sequences
Sgeod = computeGeodesic_SE3_warped(source.poses, target_new.poses,  params.n_levels);

%% Putting the output in the propoer (standardised) format 
nsamples = numel(Sgeod);
geod = cell(1, nsamples);
 
for i=1:nsamples
   % POSES  
   geod{i}.poses = Sgeod{i};
   
   alpha = (i-1) / (nsamples-1);
   
   % the betas (shape) - handle different formats and time-varying betas
   % Betas should be static shape parameters - if time-varying, use mean across time
   if isfield(source, 'betas') && isfield(target_new, 'betas')
       source_betas = source.betas;
       target_betas = target_new.betas;
       source_size = size(source_betas);
       target_size = size(target_betas);
       
       % Convert time-varying betas to static if needed
       % If time-varying [num_betas x num_frames] or [num_frames x num_betas], use FIRST FRAME (not mean)
       if length(source_size) == 2 && min(source_size) > 1
           % Time-varying: use FIRST FRAME's beta (betas should be static)
           if source_size(1) < source_size(2)
               % [num_betas x num_frames] -> [num_betas x 1] (use first frame)
               source_betas_static = source_betas(:, 1);
           else
               % [num_frames x num_betas] -> [num_betas x 1] (use first frame)
               source_betas_static = source_betas(1, :)';
           end
       else
           % Already static
           if source_size(1) > source_size(2) && source_size(2) == 1
               source_betas_static = source_betas;
           elseif source_size(2) > source_size(1) && source_size(1) == 1
               source_betas_static = source_betas';
           else
               source_betas_static = source_betas(:);
           end
       end
       
       if length(target_size) == 2 && min(target_size) > 1
           % Time-varying: use FIRST FRAME's beta (betas should be static)
           if target_size(1) < target_size(2)
               % [num_betas x num_frames] -> [num_betas x 1] (use first frame)
               target_betas_static = target_betas(:, 1);
           else
               % [num_frames x num_betas] -> [num_betas x 1] (use first frame)
               target_betas_static = target_betas(1, :)';
           end
       else
           % Already static
           if target_size(1) > target_size(2) && target_size(2) == 1
               target_betas_static = target_betas;
           elseif target_size(2) > target_size(1) && target_size(1) == 1
               target_betas_static = target_betas';
           else
               target_betas_static = target_betas(:);
           end
       end
       
       % Ensure same length for interpolation
       if length(source_betas_static) == length(target_betas_static)
           % Interpolate static betas (these are constant across all frames)
           geod{i}.betas_static = (1 - alpha) * source_betas_static + alpha * target_betas_static;
           
           % ALWAYS replicate static betas to match geodesic frame count
           % Get frame count from the geodesic poses (from first joint)
           n_frames = size(geod{i}.poses{1}, 3);
           
           % Replicate static betas to [num_betas x n_frames] format
           % to match SE3 format expectations
           geod{i}.betas = repmat(geod{i}.betas_static, 1, n_frames);
       else
           % If sizes differ, extract static from source and replicate
           if length(source_size) == 2 && min(source_size) > 1
               % Use first frame's beta (not mean)
               if source_size(1) < source_size(2)
                   source_betas_static_fallback = source_betas(:, 1);
               else
                   source_betas_static_fallback = source_betas(1, :)';
               end
           else
               source_betas_static_fallback = source_betas(:);
           end
           n_frames = size(geod{i}.poses{1}, 3);
           geod{i}.betas = repmat(source_betas_static_fallback, 1, n_frames);
       end
   elseif isfield(source, 'betas')
       % Use source betas - extract static and replicate
       source_betas_fallback = source.betas;
       source_size_fallback = size(source_betas_fallback);
       if length(source_size_fallback) == 2 && min(source_size_fallback) > 1
           % Time-varying: use first frame's beta (not mean)
           if source_size_fallback(1) < source_size_fallback(2)
               source_betas_static_fallback = source_betas_fallback(:, 1);
           else
               source_betas_static_fallback = source_betas_fallback(1, :)';
           end
       else
           source_betas_static_fallback = source_betas_fallback(:);
       end
       n_frames = size(geod{i}.poses{1}, 3);
       geod{i}.betas = repmat(source_betas_static_fallback, 1, n_frames);
   elseif isfield(target_new, 'betas')
       % Use target betas - extract static and replicate
       target_betas_fallback = target_new.betas;
       target_size_fallback = size(target_betas_fallback);
       if length(target_size_fallback) == 2 && min(target_size_fallback) > 1
           % Time-varying: use first frame's beta (not mean)
           if target_size_fallback(1) < target_size_fallback(2)
               target_betas_static_fallback = target_betas_fallback(:, 1);
           else
               target_betas_static_fallback = target_betas_fallback(1, :)';
           end
       else
           target_betas_static_fallback = target_betas_fallback(:);
       end
       n_frames = size(geod{i}.poses{1}, 3);
       geod{i}.betas = repmat(target_betas_static_fallback, 1, n_frames);
   end
   
   % the trans
%   geod{i}.trans = (1 - alpha) * source.trans + alpha * target_new.trans;
   
   % timestamps
   geod{i}.timestamp = linspace(0, 1, numel(gam{1}));
end

%% Return the aligned sequences for visualization
source_aligned = source;  % Source remains unchanged
target_aligned = target_new;  % Target after temporal alignment




end