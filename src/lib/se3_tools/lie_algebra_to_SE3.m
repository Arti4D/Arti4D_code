function B = lie_algebra_to_SE3(vec)
% vec is an element of lie algebra and consists of rotation vector (the first 3 components)
% and a translation vector (the last 3 components)
%
% The rotation vector is vector-angle rotation
%
% B \in SE(3) is a 4x4 transformation matrix 
%
u1 = vec(1);
u2 = vec(2);
u3 = vec(3);
w1 = vec(4);
w2 = vec(5);
w3 = vec(6);

% The skew matrix
tmp = [0 -u3 u2 w1; ...
       u3 0 -u1 w2; ...
       -u2 u1 0 w3; ...
       0 0 0 0];
B   = expm(tmp);

% [V,D] = EIG(tmp);
% B = V * diag(exp(diag(D)))/V;

% The exp map to get the 4x4 SE(3) matrix
% tmp = [0 -u3 u2; ...
%        u3 0 -u1; ...
%        -u2 u1 0];
%    
% R = expm(tmp);
% B = [R [w1; w2; w3]; 0 0 0 1];
   

