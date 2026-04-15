function j_h = getJoints(h, joints_idx)

j_h = [];
for jx=1:numel(joints_idx),
    j = joints_idx(jx);
    X = h( 6 * (j-1) + 1: 6*j, :);
    j_h = [j_h; X];
end


return