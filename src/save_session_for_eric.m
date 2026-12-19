%% Save one session of spikes and behavior labels for Eric
%
% Edit the session settings below, then run this script. Spikes and bouts
% load through load_session_data, so a session that has
% alignment/alignment_parameters.txt is aligned before the save.
% Spike times and bout times are seconds from the first neural-clock sample.
%
% Neural data are lists:
%   spikeTimes        - every kept spike time (s), sorted
%   unitIds           - unit ID for each spike (same length as spikeTimes)
%   spikeTimesByUnit  - one spike-time list per unit
%   unitIdList        - unit IDs matching spikeTimesByUnit
%   unitAreas         - brain-area label for each unit in unitIdList
%
% Behavior labels and times:
%   behaviorLabels      - bout name for each bout
%   behaviorStartTimes  - bout start (s)
%   behaviorEndTimes    - bout end (s)
%   behaviorIds         - integer id per bout (order of first appearance)
%   readme              - field notes plus a behaviorIds-to-label key
%
% The file is written to dropPath as <sessionName>ForEric.mat.

subjectName = 'ey9166';
sessionName = 'ey9166_2026_03_19';
sessionType = 'spontaneous';  % 'spontaneous' or 'interval'
brainAreas = {'M23', 'M56', 'DS', 'VS'};  % areas to keep
brainAreas = {'M23', 'M56'};  % areas to keep
collectStart = 0;             % seconds on the loaded (aligned) clock
collectEnd = [];              % seconds; [] keeps the full session

srcPath = fileparts(mfilename('fullpath'));
addpath(srcPath);
addpath(fullfile(srcPath, 'data_prep'));
addpath(fullfile(srcPath, 'session_prep', 'data_prep'));
addpath(fullfile(srcPath, 'session_prep', 'utils'));
addpath(fullfile(srcPath, 'criticality', 'scripts'));
addpath(fullfile(srcPath, 'spontaneous'));
addpath(fullfile(srcPath, 'interval_timing_task'));

paths = get_paths();
if exist('readNPY', 'file') ~= 2
  addpath(fullfile(paths.homePath, 'toolboxes', 'npy-matlab', 'npy-matlab'));
end

opts = neuro_behavior_options();
opts.collectStart = collectStart;
opts.collectEnd = collectEnd;
opts.loadBehaviorLabels = true;
opts.useSpikeTimes = true;
opts.removeSome = false;  % keep every accepted unit in the requested areas

loadArgs = build_session_load_args(sessionType, sessionName, opts, subjectName);
dataStruct = load_session_data(sessionType, 'spikes', loadArgs{:});

if ~isfield(dataStruct, 'spikeTimes') || isempty(dataStruct.spikeTimes)
  error('save_session_for_eric:NoSpikes', ...
    'No spike times loaded for %s / %s.', subjectName, sessionName);
end
if ~isfield(dataStruct, 'dataBhv') || isempty(dataStruct.dataBhv)
  error('save_session_for_eric:NoBouts', ...
    'No bout table loaded for %s / %s.', subjectName, sessionName);
end

brainAreas = normalize_brain_areas(brainAreas);
[unitIdList, unitAreas] = unit_ids_for_areas(dataStruct, brainAreas);
if isempty(unitIdList)
  error('save_session_for_eric:NoNeurons', ...
    'No neurons in areas %s for %s / %s.', strjoin(brainAreas, ', '), ...
    subjectName, sessionName);
end

keepSpikes = ismember(dataStruct.spikeClusters, unitIdList);
spikeTimes = double(dataStruct.spikeTimes(keepSpikes));
unitIds = dataStruct.spikeClusters(keepSpikes);
spikeTimes = spikeTimes(:);
unitIds = unitIds(:);
[spikeTimes, sortIdx] = sort(spikeTimes);
unitIds = unitIds(sortIdx);

spikeTimesByUnit = spike_times_by_unit(spikeTimes, unitIds, unitIdList);

[behaviorLabels, behaviorIds, behaviorStartTimes, behaviorEndTimes] = ...
  bout_labels_and_times(dataStruct.dataBhv);

saveFile = fullfile(paths.dropPath, [sessionName, 'ForEric.mat']);
readme = build_save_readme(subjectName, sessionName, sessionType, brainAreas, ...
  behaviorLabels, behaviorIds);
save(saveFile, 'spikeTimes', 'unitIds', 'spikeTimesByUnit', 'unitIdList', ...
  'unitAreas', 'behaviorLabels', 'behaviorStartTimes', 'behaviorEndTimes', ...
  'behaviorIds', 'subjectName', 'sessionName', 'sessionType', 'brainAreas', ...
  'readme', '-v7.3');

fprintf('\n=== Saved session for Eric ===\n');
fprintf('Subject / session: %s / %s (%s)\n', subjectName, sessionName, sessionType);
fprintf('Areas: %s\n', strjoin(brainAreas, ', '));
fprintf('Units: %d\n', numel(unitIdList));
fprintf('Spikes: %d\n', numel(spikeTimes));
fprintf('Bouts: %d\n', numel(behaviorLabels));
if ~isempty(spikeTimes)
  fprintf('Spike time range: %.3f to %.3f s\n', spikeTimes(1), spikeTimes(end));
end
fprintf('Wrote %s\n', saveFile);

function brainAreas = normalize_brain_areas(brainAreas)
% NORMALIZE_BRAIN_AREAS - Cell of area names from a char, string, or cell
%
% Variables:
%   brainAreas - User-specified areas, e.g. {'M23','M56'} or 'M56'
%
% Goal:
%   Accept the common ways a script setting can name one or more areas.
%
% Returns:
%   brainAreas - Column cell of area name strings

if ischar(brainAreas) || isstring(brainAreas)
  brainAreas = cellstr(brainAreas);
end
if ~iscell(brainAreas) || isempty(brainAreas)
  error('save_session_for_eric:BadAreas', ...
    'brainAreas must name at least one area, e.g. {''M23'',''M56''}.');
end
brainAreas = cellstr(brainAreas(:));
for iArea = 1:numel(brainAreas)
  brainAreas{iArea} = char(strtrim(brainAreas{iArea}));
end
end

function [unitIdList, unitAreas] = unit_ids_for_areas(dataStruct, brainAreas)
% UNIT_IDS_FOR_AREAS - Cluster ids and area labels for the requested areas
%
% Variables:
%   dataStruct - Session struct with .areas and .idLabel
%   brainAreas - Cell of area names to keep
%
% Goal:
%   Collect the accepted units that belong to any requested area, keeping
%   the first occurrence of each unit id.
%
% Returns:
%   unitIdList - Column of unique unit IDs
%   unitAreas  - Area name for each unit in unitIdList

unitIdList = [];
unitAreas = {};
if ~isfield(dataStruct, 'areas') || ~isfield(dataStruct, 'idLabel')
  error('save_session_for_eric:NoAreaLabels', ...
    'Loaded session is missing area labels.');
end

for iArea = 1:numel(brainAreas)
  areaName = brainAreas{iArea};
  areaIdx = find(strcmp(dataStruct.areas, areaName), 1);
  if isempty(areaIdx)
    error('save_session_for_eric:UnknownArea', ...
      'Brain area %s is not in this session. Loaded areas: %s.', ...
      areaName, strjoin(dataStruct.areas, ', '));
  end
  areaIds = dataStruct.idLabel{areaIdx}(:);
  unitIdList = [unitIdList; areaIds]; %#ok<AGROW>
  unitAreas = [unitAreas; repmat({areaName}, numel(areaIds), 1)]; %#ok<AGROW>
end

[unitIdList, keepIdx] = unique(unitIdList, 'stable');
unitAreas = unitAreas(keepIdx);
end

function spikeTimesByUnit = spike_times_by_unit(spikeTimes, unitIds, unitIdList)
% SPIKE_TIMES_BY_UNIT - One spike-time list per unit
%
% Variables:
%   spikeTimes - Spike times (s), same length as unitIds
%   unitIds    - Unit ID for each spike
%   unitIdList - Units to collect, in the saved order
%
% Goal:
%   Split the concatenated spike list into one vector per unit.
%
% Returns:
%   spikeTimesByUnit - Cell array of spike-time columns, one per unit

nUnits = numel(unitIdList);
spikeTimesByUnit = cell(nUnits, 1);
[isKept, unitLoc] = ismember(unitIds, unitIdList);
for iUnit = 1:nUnits
  spikeTimesByUnit{iUnit} = spikeTimes(isKept & unitLoc == iUnit);
end
end

function [behaviorLabels, behaviorIds, startS, endS] = bout_labels_and_times(dataBhv)
% BOUT_LABELS_AND_TIMES - Behavior names, ids, and bout times
%
% Variables:
%   dataBhv - Bout table with StartTime, Dur, and Name
%
% Goal:
%   Pack the loaded ethogram into lists. Integer ids follow first
%   appearance of each behavior string.
%
% Returns:
%   behaviorLabels - Bout names
%   behaviorIds    - Id (1..n) for each bout
%   startS         - Bout starts (s)
%   endS           - Bout ends (s)

names = dataBhv.Name;
if isstring(names)
  names = cellstr(names);
elseif ischar(names)
  names = cellstr(names);
end
behaviorLabels = names(:);
[~, ~, behaviorIds] = unique(behaviorLabels, 'stable');
startS = dataBhv.StartTime(:);
endS = startS + dataBhv.Dur(:);
end

function readme = build_save_readme(subjectName, sessionName, sessionType, ...
    brainAreas, behaviorLabels, behaviorIds)
% BUILD_SAVE_README - Short description stored in the .mat file
%
% Variables:
%   subjectName     - Subject folder
%   sessionName     - Session folder
%   sessionType     - 'spontaneous' or 'interval'
%   brainAreas      - Areas kept in this file
%   behaviorLabels  - Bout name for each bout
%   behaviorIds     - Integer id for each bout
%
% Goal:
%   Describe the saved fields and list the behaviorIds-to-label key.
%
% Returns:
%   readme - Character vector describing the saved fields, clock, and id key

readme = sprintf([ ...
  'Session %s / %s (%s). Areas: %s.\n', ...
  'Times are seconds from the first neural-clock sample.\n', ...
  'spikeTimes and unitIds are matching lists, one entry per spike.\n', ...
  'spikeTimesByUnit{i} holds the spikes of unitIdList(i) in unitAreas{i}.\n', ...
  'behaviorLabels, behaviorStartTimes, behaviorEndTimes, and behaviorIds ', ...
  'are matching lists, one entry per bout.\n', ...
  'behaviorId key:\n%s'], ...
  subjectName, sessionName, sessionType, strjoin(brainAreas, ', '), ...
  behavior_id_key_text(behaviorLabels, behaviorIds));
end

function keyText = behavior_id_key_text(behaviorLabels, behaviorIds)
% BEHAVIOR_ID_KEY_TEXT - One line per behaviorIds value and its label
%
% Variables:
%   behaviorLabels - Bout name for each bout
%   behaviorIds    - Integer id for each bout
%
% Goal:
%   Map each unique behaviorIds value to the label used on those bouts.
%
% Returns:
%   keyText - Lines of the form "  <id>  <label>"

if isempty(behaviorIds)
  keyText = '  (no bouts)';
  return;
end

[uniqueIds, firstIdx] = unique(behaviorIds(:), 'stable');
keyLines = cell(numel(uniqueIds), 1);
for iId = 1:numel(uniqueIds)
  keyLines{iId} = sprintf('  %d  %s', uniqueIds(iId), behaviorLabels{firstIdx(iId)});
end
keyText = strjoin(keyLines, newline);
end
