function [H, start_p] = Combine_joint_seq_H(seqs)
% seqs{i} is the trajectory of the i-th joint
%
% H is the SRVF representation, which is translation invariant
% - to recover the original trajectory from H with the exact translation,
% need to save in start_p the first frame of the trajectory ses
%

n_joints = length(seqs);   % no. of joints
H = [];
for i = 1:n_joints
    
    K = path_to_h_se3(seqs{i}); 
    h{i} = se3tolie_algebra(K);
    
    H = [H; h{i}];
    
    % The first frame
    q{i} = squeeze(h{i}(:,:, 1));
end

if nargout > 1
    start_p = q;
end
%pause