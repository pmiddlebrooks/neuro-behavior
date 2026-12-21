function [labelIds, labelNames, idKey] = bout_label_id_map(labels)
% BOUT_LABEL_ID_MAP - Fixed integer key for current bouts.csv names
%
% Variables:
%   labels - Optional. Behavior names (cell/string/char) or integer ids.
%            Omit or pass [] to return only the key.
%
% Goal:
%   Map the current bout vocabulary onto a session-stable integer key.
%   First-appearance ids from the loaders are not used.
%
% Returns:
%   labelIds   - Integer id per input label. Unknown names are NaN.
%   labelNames - Canonical name per input label. Unknown ids are ''.
%   idKey      - Struct with fields .ids, .names (the full 1-9 key)
%
% Key:
%   1 inactive
%   2 face/head/paw groom
%   3 itch
%   4 body groom
%   5 locomotion
%   6 rear
%   7 right turn
%   8 left turn
%   9 eating

idKey = struct();
idKey.ids = (1:9)';
idKey.names = { ...
  'inactive'; ...
  'face/head/paw groom'; ...
  'itch'; ...
  'body groom'; ...
  'locomotion'; ...
  'rear'; ...
  'right turn'; ...
  'left turn'; ...
  'eating'};

if nargin < 1 || isempty(labels)
  labelIds = idKey.ids;
  labelNames = idKey.names;
  return;
end

if isnumeric(labels) || islogical(labels)
  [labelIds, labelNames] = map_ids_to_names(labels, idKey);
  return;
end

if ischar(labels)
  labels = cellstr(labels);
elseif isstring(labels)
  labels = cellstr(labels);
elseif iscategorical(labels)
  labels = cellstr(labels);
end
if ~iscell(labels)
  error('bout_label_id_map:BadInput', ...
    'labels must be names or integer ids.');
end

labels = labels(:);
nLabel = numel(labels);
labelIds = nan(nLabel, 1);
labelNames = repmat({''}, nLabel, 1);
unknownNames = {};
for iLabel = 1:nLabel
  thisName = strtrim(char(labels{iLabel}));
  matchIdx = find(strcmpi(idKey.names, thisName), 1);
  if isempty(matchIdx)
    if ~isempty(thisName)
      unknownNames{end + 1} = thisName; %#ok<AGROW>
    end
    continue;
  end
  labelIds(iLabel) = idKey.ids(matchIdx);
  labelNames{iLabel} = idKey.names{matchIdx};
end

unknownNames = unique(unknownNames, 'stable');
if ~isempty(unknownNames)
  warning('bout_label_id_map:UnknownName', ...
    'Unknown bout name(s): %s. Mapped to NaN / unlabeled.', ...
    strjoin(unknownNames, ', '));
end
end

function [labelIds, labelNames] = map_ids_to_names(labels, idKey)
% MAP_IDS_TO_NAMES - Canonical names for integer bout ids

labelIds = double(labels(:));
nLabel = numel(labelIds);
labelNames = repmat({''}, nLabel, 1);
unknownIds = [];
for iLabel = 1:nLabel
  thisId = labelIds(iLabel);
  if ~isfinite(thisId)
    labelIds(iLabel) = nan;
    continue;
  end
  matchIdx = find(idKey.ids == thisId, 1);
  if isempty(matchIdx)
    unknownIds(end + 1) = thisId; %#ok<AGROW>
    labelIds(iLabel) = nan;
    continue;
  end
  labelNames{iLabel} = idKey.names{matchIdx};
end

unknownIds = unique(unknownIds);
if ~isempty(unknownIds)
  warning('bout_label_id_map:UnknownId', ...
    'Unknown bout id(s): %s. Mapped to NaN / unlabeled.', ...
    mat2str(unknownIds));
end
end
