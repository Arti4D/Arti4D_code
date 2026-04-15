function poses_smooth = smooth_axis_angle_sequence(poses)
%SMOOTH_AXIS_ANGLE_SEQUENCE Apply temporal smoothing to axis-angle pose sequences
%
% Input:
%   poses: [N_frames x (3*N_joints)] pose parameters in axis-angle format
%
% Output:
%   poses_smooth: [N_frames x (3*N_joints)] temporally smoothed poses
%
% This function ensures temporal continuity by detecting and fixing
% axis-angle discontinuities caused by branch cuts.

N_frames = size(poses, 1);
N_params = size(poses, 2);
N_joints = N_params / 3;

poses_smooth = poses;

% Process each joint separately
for joint_idx = 1:N_joints
    joint_start = (joint_idx-1)*3 + 1;
    joint_end = joint_idx*3;
    
    joint_poses = poses(:, joint_start:joint_end);  % [N_frames x 3]
    
    % Detect and fix discontinuities
    for frame_idx = 2:N_frames
        prev_aa = joint_poses(frame_idx-1, :);  % Previous axis-angle
        curr_aa = joint_poses(frame_idx, :);    % Current axis-angle
        
        % Compute the angular distance
        dist_original = norm(curr_aa - prev_aa);
        
        % If the distance is too large, check if flipping helps
        if dist_original > pi
            % Try alternative representations
            % Option 1: Flip axis and adjust angle (θ around n = (2π-θ) around -n)
            curr_angle = norm(curr_aa);
            if curr_angle > 1e-6
                curr_axis = curr_aa / curr_angle;
                alt_aa1 = -(2*pi - curr_angle) * curr_axis;
                dist_alt1 = norm(alt_aa1 - prev_aa);
                
                % Option 2: Add 2π in the same direction
                alt_aa2 = curr_aa + 2*pi * curr_axis;
                dist_alt2 = norm(alt_aa2 - prev_aa);
                
                % Option 3: Subtract 2π in the same direction  
                alt_aa3 = curr_aa - 2*pi * curr_axis;
                dist_alt3 = norm(alt_aa3 - prev_aa);
                
                % Choose the representation with minimum distance
                [min_dist, min_idx] = min([dist_original, dist_alt1, dist_alt2, dist_alt3]);
                
                if min_idx == 2
                    joint_poses(frame_idx, :) = alt_aa1;
                elseif min_idx == 3
                    joint_poses(frame_idx, :) = alt_aa2;
                elseif min_idx == 4
                    joint_poses(frame_idx, :) = alt_aa3;
                end
            end
        end
    end
    
    poses_smooth(:, joint_start:joint_end) = joint_poses;
end

% Optional: Apply a gentle low-pass filter to further smooth
% (Only for very fast motions that might have numerical noise)
% Uncomment if needed:
% for joint_idx = 1:N_joints
%     joint_start = (joint_idx-1)*3 + 1;
%     joint_end = joint_idx*3;
%     
%     for dim = joint_start:joint_end
%         poses_smooth(:, dim) = smooth(poses_smooth(:, dim), 3, 'moving');
%     end
% end

end

