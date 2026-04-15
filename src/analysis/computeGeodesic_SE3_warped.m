function Sgeod = computeGeodesic_SE3_warped(source, target, n_levels)
% Input
% - source and target are in SE3 representation

Reg{1} = source;
Reg{2} = target;
mu     = unwarped_sequence_mean(Reg);    % because they are already temporally registered

if n_levels>1    
    Sgeod1 = computeGeodesic_SE3_warped(Reg{1}, mu, n_levels-1);
    Sgeod2 = computeGeodesic_SE3_warped(mu, Reg{2}, n_levels-1);
    
    % Doing [Sgeod1, Sgeod2(2:end)];
    Sgeod = Sgeod1;
    n = numel(Sgeod); 
    for i=2:numel(Sgeod2)
        Sgeod{n+i-1} = Sgeod2{i};
    end
    
else
    Sgeod{1} = Reg{1};
    Sgeod{2} = mu;
    Sgeod{3} = Reg{2};    
end
