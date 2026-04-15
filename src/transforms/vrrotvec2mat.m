function R = vrrotvec2mat(axisAngle)
    % Replacement for vrrotvec2mat from Robotics System Toolbox
    % Converts axis-angle representation to rotation matrix
    % 
    % Input: axisAngle - [axis_x, axis_y, axis_z, angle] (4x1 or 1x4 vector)
    % Output: R - 3x3 rotation matrix
    
    axisAngle = axisAngle(:);  % Ensure column vector
    
    if length(axisAngle) ~= 4
        error('Input must be a 4-element vector [axis_x, axis_y, axis_z, angle]');
    end
    
    axis = axisAngle(1:3);
    angle = axisAngle(4);
    
    % Handle zero rotation
    if abs(angle) < 1e-12
        R = eye(3);
        return;
    end
    
    % Normalize axis
    axis = axis / norm(axis);
    
    % Rodrigues' rotation formula
    K = [0, -axis(3), axis(2);
         axis(3), 0, -axis(1);
         -axis(2), axis(1), 0];
    
    R = eye(3) + sin(angle) * K + (1 - cos(angle)) * (K * K);
end
