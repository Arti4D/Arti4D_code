function axis_angle_vec = rotmat2axisangle_stable(R, prev_axis_angle)
%ROTMAT2AXISANGLE_STABLE Convert rotation matrix to axis-angle with temporal continuity
%
% Input:
%   R: 3x3 rotation matrix
%   prev_axis_angle (optional): [3x1] previous axis-angle to ensure continuity
%
% Output:
%   axis_angle_vec: [3x1] axis-angle representation (axis * angle)
%
% This function ensures temporal continuity by choosing the axis-angle
% representation closest to the previous one when multiple representations exist.

% Use the matrix logarithm method for numerical stability
% R = exp([w]×) where [w]× is the skew-symmetric matrix of w
% log(R) = [w]× 

% Compute the angle
trace_R = trace(R);
theta = acos((trace_R - 1) / 2);

% Handle special cases
if theta < 1e-10
    % Near identity rotation
    axis_angle_vec = zeros(3, 1);
    return;
end

if abs(theta - pi) < 1e-6
    % Rotation by π - need to handle carefully
    % Find the axis from the eigenvector corresponding to eigenvalue 1
    [V, D] = eig(R);
    [~, idx] = max(abs(diag(D) - 1) < 1e-6);
    axis = real(V(:, idx));
    axis = axis / norm(axis);
    
    % Choose sign based on previous frame if available
    if nargin > 1 && ~isempty(prev_axis_angle) && norm(prev_axis_angle) > 1e-10
        prev_axis = prev_axis_angle / norm(prev_axis_angle);
        if dot(axis, prev_axis) < 0
            axis = -axis;
        end
    end
    
    axis_angle_vec = theta * axis;
    return;
end

% General case: extract axis from skew-symmetric part
axis = [R(3,2) - R(2,3); 
        R(1,3) - R(3,1); 
        R(2,1) - R(1,2)] / (2 * sin(theta));

% Normalize axis (should already be normalized, but just in case)
axis = axis / norm(axis);

% Construct axis-angle
axis_angle_vec = theta * axis;

% If previous axis-angle is provided, ensure continuity
if nargin > 1 && ~isempty(prev_axis_angle) && norm(prev_axis_angle) > 1e-10
    % Check if the alternative representation (2π-θ around -axis) is closer
    alt_axis_angle = -(2*pi - theta) * axis;
    
    dist_original = norm(axis_angle_vec - prev_axis_angle);
    dist_alternative = norm(alt_axis_angle - prev_axis_angle);
    
    if dist_alternative < dist_original
        axis_angle_vec = alt_axis_angle;
    end
end

end

