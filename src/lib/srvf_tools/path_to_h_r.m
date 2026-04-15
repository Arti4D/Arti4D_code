function h = path_to_h_r(p)
% This is the SRVF representation
%
% Why is the sqrt(3) needed?

[n,T]= size(p);
h    = zeros(n,T);

for i=1:T-1 
    
    % derivative of alpha
    alphadot = T*(p(:,i+1)-p(:,i));
    if norm(norm(alphadot,2))>0.0001
        h(:,i)=alphadot/sqrt(  sqrt(3)* norm(alphadot,2)  );%phi=sqrt(3)
    end
end

h(:,T) = h(:,T-1);