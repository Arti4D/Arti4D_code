function [resampled_motion, gamma_true] = randomResampleMotion(motion, options)
% RANDOMRESAMPLEMOTION Apply random temporal warping to a motion sequence
%
% This function creates a temporally warped version of a motion by applying
% a random monotonic time warping function (gamma). The true warping is
% recorded and returned for evaluation purposes.
%
% The warping is generated using a direct random approach:
% - Generate random positive increments from an exponential distribution
% - Cumulative sum and normalize to [0, 1]
% - This produces natural random speed variations (slow-downs and speed-ups)
%
% Inputs:
%   motion - Struct with fields:
%            .trans: [N x 3] translation
%            .poses: [N x 165] pose parameters  
%            .betas: [16 x 1] shape parameters
%            .fname: motion name (optional)
%   options - Struct (optional)
%             .warp_strength: Controls warping intensity (default: 1.0)
%                            Higher values = more extreme warping
%
% Outputs:
%   resampled_motion - Warped motion with same structure as input
%   gamma_true - [N x 1] True warping function applied (maps new time to original time)
%
% Example:
%   [warped, gamma] = randomResampleMotion(motion);
%   [warped, gamma] = randomResampleMotion(motion, struct('warp_strength', 3.0));

    % Parse options
    if nargin < 2
        options = struct();
    end
    
    % Get warp strength (default 1.0 for subtle warping)
    if isfield(options, 'warp_strength')
        warp_strength = options.warp_strength;
    else
        warp_strength = 1.0;
    end
    
    % Get motion dimensions
    N = size(motion.trans, 1);
    
    % Generate random monotonic warping function gamma using control points
    % gamma maps new time [0,1] to original time [0,1]
    % It must be monotonically increasing: gamma(0) = 0, gamma(1) = 1
    %
    % SMOOTH CONTROL POINT APPROACH:
    % Use 5 control points with pchip interpolation for smooth warping
    
    num_knots = 5;  % Number of control points
    
    % Generate random control points
    % First and last are fixed at 0 and 1
    knot_x = linspace(0, 1, num_knots)';
    
    % Generate random y-values for middle knots
    % Use warp_strength to control the deviation from uniform warping
    knot_y = zeros(num_knots, 1);
    knot_y(1) = 0;  % Start at 0
    knot_y(end) = 1;  % End at 1
    
    % For middle knots, add random perturbations scaled by warp_strength
    for i = 2:num_knots-1
        % Expected position for uniform warping
        expected_y = knot_x(i);
        
        % Add random perturbation
        % Scale by warp_strength and constrain to stay monotonic
        max_deviation = warp_strength * 0.15;  % Maximum deviation from uniform
        
        % Random perturbation in [-max_deviation, +max_deviation]
        perturbation = (rand() - 0.5) * 2 * max_deviation;
        
        % Apply perturbation but ensure monotonicity
        knot_y(i) = expected_y + perturbation;
        
        % Clamp to ensure monotonicity
        if knot_y(i) <= knot_y(i-1)
            knot_y(i) = knot_y(i-1) + 0.01;
        end
        if i < num_knots && knot_y(i) >= knot_x(i+1)
            knot_y(i) = knot_x(i+1) - 0.01;
        end
    end
    
    % Interpolate to get smooth gamma function using pchip
    t_query = linspace(0, 1, N)';
    gamma_true = interp1(knot_x, knot_y, t_query, 'pchip');
    
    % Ensure strict monotonicity and bounds
    gamma_true(1) = 0;
    gamma_true(end) = 1;
    for i = 2:N
        if gamma_true(i) <= gamma_true(i-1)
            gamma_true(i) = gamma_true(i-1) + 1e-6;
        end
    end
    
    % Normalize to [0, 1] (should already be close)
    gamma_true = (gamma_true - gamma_true(1)) / (gamma_true(end) - gamma_true(1));
    
    % Apply warping to motion data
    % gamma_true(i) tells us what original time corresponds to new time i
    % We need to interpolate motion data at gamma_true positions
    
    t_original = linspace(0, 1, N)';
    
    % Warp translation
    resampled_trans = zeros(N, 3);
    for dim = 1:3
        resampled_trans(:, dim) = interp1(t_original, motion.trans(:, dim), ...
                                          gamma_true, 'pchip');
    end
    
    % Warp poses
    resampled_poses = zeros(N, size(motion.poses, 2));
    for dim = 1:size(motion.poses, 2)
        resampled_poses(:, dim) = interp1(t_original, motion.poses(:, dim), ...
                                          gamma_true, 'pchip');
    end
    
    % Shape parameters don't change
    resampled_betas = motion.betas;
    
    % Create output struct
    resampled_motion = struct();
    resampled_motion.trans = resampled_trans;
    resampled_motion.poses = resampled_poses;
    resampled_motion.betas = resampled_betas;
    
    % Warp joints if present, otherwise set to dummy
    % Joints format is [N, 3, num_joints] as expected by toSE3
    if isfield(motion, 'joints') && ~isempty(motion.joints)
        % Warp joints: format is [N, 3, num_joints]
        joints_size = size(motion.joints);
        N_joints = joints_size(1);
        num_coords = joints_size(2);  % Should be 3
        num_joints = joints_size(3);
        
        resampled_joints = zeros(N, num_coords, num_joints);
        for j = 1:num_joints
            for dim = 1:num_coords
                resampled_joints(:, dim, j) = interp1(t_original, motion.joints(:, dim, j), ...
                                                      gamma_true, 'pchip');
            end
        end
        resampled_motion.joints = resampled_joints;
    else
        % Create dummy joints in [N, 3, num_joints] format
        resampled_motion.joints = zeros(N, 3, 55);
    end
    
    if isfield(motion, 'fname')
        resampled_motion.fname = [motion.fname, '_resampled'];
    end
    
    if isfield(motion, 'timestamp')
        resampled_motion.timestamp = motion.timestamp;
    end
end

