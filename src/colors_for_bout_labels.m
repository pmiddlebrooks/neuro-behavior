function colors = colors_for_bout_labels(labelNames)
% COLORS_FOR_BOUT_LABELS - RGB color for each bout behavior name
%
% Variables:
%   labelNames - Cell array or string array of behavior labels (one per row
%                of the color matrix). Names are matched ignoring case.
%
% Goal:
%   Assign a fixed color to each behavior in the current bout vocabulary.
%   A name that is not in the list is light gray.
%
% Returns:
%   colors - [nLabel x 3] RGB, rows in 0..1, same order as labelNames
%
% Label colors:
%   body groom            purple
%   face/head/paw groom   blue
%   inactive              gray
%   itch                  orange
%   left turn             red
%   locomotion            green
%   rear                  yellow
%   right turn            pink
%   eating                brown

if isstring(labelNames)
  labelNames = cellstr(labelNames);
elseif ischar(labelNames)
  labelNames = cellstr(labelNames);
end
labelNames = labelNames(:);

knownNames = { ...
  'body groom'; ...
  'face/head/paw groom'; ...
  'inactive'; ...
  'itch'; ...
  'left turn'; ...
  'locomotion'; ...
  'rear'; ...
  'right turn'; ...
  'eating'};
knownColors = [ ...
  0.55 0.15 0.75; ...  % purple
  0.12 0.35 0.85; ...  % blue
  0.75 0.75 0.75; ...  % gray
  0.95 0.50 0.10; ...  % orange
  0.85 0.15 0.15; ...  % red
  0.15 0.60 0.20; ...  % green
  0.93 0.80 0.08; ...  % yellow
  0.95 0.45 0.70; ...  % pink
  0.45 0.28 0.12];     % brown

nLabel = numel(labelNames);
colors = repmat([0.55 0.55 0.55], nLabel, 1);
for iLabel = 1:nLabel
  labelName = strtrim(labelNames{iLabel});
  matchIdx = find(strcmpi(knownNames, labelName), 1);
  if isempty(matchIdx)
    warning('colors_for_bout_labels:UnknownLabel', ...
      'No color assigned for behavior "%s"; using gray.', labelName);
    continue;
  end
  colors(iLabel, :) = knownColors(matchIdx, :);
end
end
