function mu = unwarped_sequence_mean(seq)
%
% The mean is computed in SE(3) without going through the SRVF
%
%
N = length(seq);        % no. of surfaces       
J = length(seq{1});     % no. of joints
T = size(seq{1}{1}, 3); % no. of frames

for j = 1:J   
    for n = 1:N
        tmp{j}{n} = seq{n}{j};
    end
    mu{j} = unwarped_mean(tmp{j});
end

end