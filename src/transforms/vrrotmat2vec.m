function axis_angle = vrrotmat2vec(R)
    % Replacement for vrrotmat2vec from Robotics System Toolbox
    % Converts a 3x3 rotation matrix R to a 4-element axis-angle vector [axis_x, axis_y, axis_z, angle]
    
    % Ensure R is a valid rotation matrix
    if ~ismatrix(R) || any(size(R) ~= 3) || abs(det(R) - 1) > 1e-6
        error('Input must be a 3x3 rotation matrix.');
    end
    
    angle = acos((trace(R) - 1) / 2);
    
    if abs(angle) < 1e-6 % Near identity
        axis_angle = [0, 0, 0, 0];
    elseif abs(angle - pi) < 1e-6 % Angle is pi (180 degrees)
        % Handle 180-degree rotation case
        % Find eigenvector for eigenvalue 1
        [V, D] = eig(R);
        [~, idx] = min(abs(diag(D) - 1));
        axis = real(V(:, idx));
        
        % Ensure axis is unit vector
        axis = axis / norm(axis);
        
        axis_angle = [axis(1), axis(2), axis(3), pi];
    else
        axis_x = (R(3,2) - R(2,3)) / (2 * sin(angle));
        axis_y = (R(1,3) - R(3,1)) / (2 * sin(angle));
        axis_z = (R(2,1) - R(1,2)) / (2 * sin(angle));
        
        axis = [axis_x; axis_y; axis_z];
        axis = axis / norm(axis); % Normalize axis vector
        
        axis_angle = [axis(1), axis(2), axis(3), angle];
    end
end
