function [end_point] = exp_map_se3(start_point, direction)
%
% Takes a start point which is an element of SE3 and a shooting vector
% (direction), which is an element of lie algebra (axis-angle rotation + translation) 
% It then finds the end point, which is an element of SE3 (a 4 x 4 matrix)
%

direction = direction(:);

w = direction(1:3);
v = direction(4:6);

theta = norm(w);
R = eye(3);
A = eye(3);
    
    
if (theta > 0)
    R = vrrotvec2mat([w/theta; theta]);

    skewmat = [    0, -w(3),  w(2);
                w(3),     0, -w(1);
               -w(2),  w(1),    0];

    skewmat_sqr = skewmat*skewmat;

    A =  eye(3) + skewmat*(1-cos(theta))/(theta^2) +...
        skewmat_sqr*(theta - sin(theta))/(theta^3);
end

end_point = start_point*[R, A*v; [0,0,0,1]];   

end
