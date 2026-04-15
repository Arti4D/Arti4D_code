function data_normalized  = normalize4DSequences(data, params)
%
% Normalize the trajectories for translation and rotation
% Each joint is represented in SE3 
%
% By default, it will do the normalization for translationb and rotation
%

if nargin < 2
    params.doTranslation = 1;
    params.doRotation    = 1;
end

if ~isfield(params, 'doTranslation')
    params.doTranslation = 1;
end

if ~isfield(params, 'doRotation')
    params.doRotation = 1;
end

for i=1:numel(data)
    data_normalized{i} = normalize4DSequence(data{i}, params);
end

