%% Population activity and bout ethogram — alignment check
%
% Edit the session settings below, then run this script. Spikes and bouts
% load through load_session_data, so a session that has
% alignment/alignment_parameters.txt is aligned before the plot.
% Spikes and bout frames are seconds from the first neural-clock sample.
% Bout frames use the camera-timestamp line in alignment_parameters.txt.
%
% Each distinct behavior string in bouts.csv gets an integer and a color,
% in order of first appearance. "inactive" is drawn gray.
%
% popActivity is the population rate (spikes/s) for brainArea. Use a single
% area (M23, M56, DS, VS) or a merge such as M23M56. '' uses every loaded neuron.

% subjectName = 'ey9166';
% sessionName = 'ey9166_2026_03_19';
% sessionType = 'spontaneous';  % 'spontaneous' or 'interval'
brainArea = 'M23M56';
binSize = 0.05;               % seconds
collectStart = 0;             % seconds on the loaded (aligned) clock
collectEnd = [];         % seconds; [] keeps the full session

srcPath = fileparts(mfilename('fullpath'));
% addpath(srcPath);
% addpath(fullfile(srcPath, 'data_prep'));
% addpath(fullfile(srcPath, 'session_prep', 'data_prep'));
% addpath(fullfile(srcPath, 'session_prep', 'utils'));
% addpath(fullfile(srcPath, 'criticality', 'scripts'));
% addpath(fullfile(srcPath, 'spontaneous'));
% addpath(fullfile(srcPath, 'interval_timing_task'));
% addpath(fullfile(srcPath, 'criticality_manuscript'));

paths = get_paths();
if exist('readNPY', 'file') ~= 2
  addpath(fullfile(paths.homePath, 'toolboxes', 'npy-matlab', 'npy-matlab'));
end

opts = neuro_behavior_options();
opts.collectStart = collectStart;
opts.collectEnd = collectEnd;
opts.loadBehaviorLabels = true;
opts.useSpikeTimes = true;

loadArgs = build_session_load_args(sessionType, sessionName, opts, subjectName);
dataStruct = load_session_data(sessionType, 'spikes', loadArgs{:});

if ~isfield(dataStruct, 'dataBhv') || isempty(dataStruct.dataBhv)
  error('ethogram_popActivity_check:NoBouts', ...
    'No bout table loaded for %s / %s.', subjectName, sessionName);
end
if ~isfield(dataStruct, 'spikeTimes') || isempty(dataStruct.spikeTimes)
  error('ethogram_popActivity_check:NoSpikes', ...
    'No spike times loaded for %s / %s.', subjectName, sessionName);
end

if ~isempty(brainArea)
  [dataStruct, areaOk] = apply_manuscript_brain_area_selection(dataStruct, brainArea);
  if ~areaOk
    error('ethogram_popActivity_check:UnknownArea', ...
      'Brain area %s is not in this session. Loaded areas: %s.', ...
      brainArea, strjoin(dataStruct.areas, ', '));
  end
end

[tStart, tEnd] = plot_time_range(dataStruct, collectStart);
[popActivity, popTime, nNeurons] = population_activity( ...
  dataStruct, tStart, tEnd, binSize, brainArea);
[labelNames, labelIds, startS, endS] = bout_label_ids(dataStruct.dataBhv);
labelColors = colors_for_bout_labels(labelNames);

report_alignment(dataStruct, subjectName, sessionName, brainArea, nNeurons, ...
  tStart, tEnd, popTime, labelNames);

fig = figure('Color', 'w', 'Name', 'popActivity + ethogram');
tiled = tiledlayout(fig, 2, 1, 'TileSpacing', 'compact', 'Padding', 'compact');

axPop = nexttile(tiled);
plot(axPop, popTime, popActivity, 'Color', [0.15 0.15 0.15], 'LineWidth', 0.7);
ylabel(axPop, 'Spikes/s');
title(axPop, sprintf('%s / %s  %s', subjectName, sessionName, area_title(brainArea)), ...
  'Interpreter', 'none');
box(axPop, 'off');
set(axPop, 'XTickLabel', []);
if tStart <= 0 && tEnd >= 0
  xline(axPop, 0, '--', 'Color', [0.4 0.4 0.4]);
end

axEth = nexttile(tiled);
hold(axEth, 'on');
legendHandles = gobjects(numel(labelNames), 1);
for iLabel = 1:numel(labelNames)
  inLabel = labelIds == iLabel;
  legendHandles(iLabel) = fill_behavior_bouts(axEth, startS(inLabel), endS(inLabel), ...
    labelColors(iLabel, :), sprintf('%d  %s', iLabel, labelNames{iLabel}));
end
hold(axEth, 'off');
xlim(axEth, [tStart, tEnd]);
ylim(axEth, [0 1]);
xlabel(axEth, 'Time (s)');
ylabel(axEth, 'Behavior');
set(axEth, 'YTick', [], 'Box', 'off', 'TickDir', 'out');
if tStart <= 0 && tEnd >= 0
  xline(axEth, 0, '--', 'Color', [0.4 0.4 0.4]);
end
legend(axEth, legendHandles, 'Location', 'eastoutside', 'Interpreter', 'none');

linkaxes([axPop, axEth], 'x');
xlim(axPop, [tStart, tEnd]);
title(tiled, sprintf('binSize = %.3g s', binSize), 'FontWeight', 'normal');

function [tStart, tEnd] = plot_time_range(dataStruct, collectStart)
% PLOT_TIME_RANGE - Seconds covered by the loaded collect window
%
% Variables:
%   dataStruct   - Session struct from load_session_data
%   collectStart - Requested start (s), used when opts has no collectStart
%
% Returns:
%   tStart, tEnd - Plot limits in seconds on the loaded clock

tStart = collectStart;
tEnd = [];
if isfield(dataStruct, 'opts')
  if isfield(dataStruct.opts, 'collectStart') && ~isempty(dataStruct.opts.collectStart)
    tStart = dataStruct.opts.collectStart;
  end
  if isfield(dataStruct.opts, 'collectEnd') && ~isempty(dataStruct.opts.collectEnd)
    tEnd = dataStruct.opts.collectEnd;
  end
end
if isempty(tEnd)
  tEnd = max(dataStruct.spikeTimes);
end
if ~(isfinite(tEnd) && tEnd > tStart)
  error('ethogram_popActivity_check:BadWindow', ...
    'collectEnd (%.3f) must be after collectStart (%.3f).', tEnd, tStart);
end
end

function [popActivity, popTime, nNeurons] = population_activity( ...
    dataStruct, tStart, tEnd, binSize, brainArea)
% POPULATION_ACTIVITY - Population firing rate for one area
%
% Variables:
%   dataStruct - Session struct with spikeTimes, spikeClusters, and idLabel
%   tStart     - Window start (s)
%   tEnd       - Window end (s)
%   binSize    - Bin width (s)
%   brainArea  - Area or merge name (e.g. 'M56', 'M23M56'); '' = all neurons
%
% Returns:
%   popActivity - Spikes per second, summed across neurons in the area
%   popTime     - Bin-center times (s)
%   nNeurons    - Neurons included in the sum

if ~isfinite(binSize) || binSize <= 0
  error('ethogram_popActivity_check:BadBinSize', 'binSize must be a positive number of seconds.');
end
neuronIds = neuron_ids_for_area(dataStruct, brainArea);
nNeurons = numel(neuronIds);
if nNeurons < 1
  error('ethogram_popActivity_check:NoNeurons', ...
    'No neurons in area %s.', area_title(brainArea));
end
countMat = bin_spikes(dataStruct.spikeTimes, dataStruct.spikeClusters, ...
  neuronIds, [tStart, tEnd], binSize);
popActivity = sum(countMat, 2) / binSize;
popTime = tStart + ((0:numel(popActivity) - 1)' + 0.5) * binSize;
end

function neuronIds = neuron_ids_for_area(dataStruct, brainArea)
% NEURON_IDS_FOR_AREA - Cluster ids for a single area or a named merge
%
% Variables:
%   dataStruct - Session struct; merged areas are already on .areas / .idLabel
%   brainArea  - Area name, or '' for every loaded neuron
%
% Returns:
%   neuronIds - Column of cluster ids

if isempty(brainArea)
  if isfield(dataStruct, 'spikeData') && isfield(dataStruct.spikeData, 'neuronIDs') ...
      && ~isempty(dataStruct.spikeData.neuronIDs)
    neuronIds = dataStruct.spikeData.neuronIDs(:);
  else
    neuronIds = unique(dataStruct.spikeClusters);
  end
  return;
end

areaIdx = [];
if isfield(dataStruct, 'areasToTest') && ~isempty(dataStruct.areasToTest)
  areaIdx = dataStruct.areasToTest(1);
end
if isempty(areaIdx) && isfield(dataStruct, 'areas')
  areaIdx = find(strcmp(dataStruct.areas, brainArea), 1);
end
if isempty(areaIdx) || ~isfield(dataStruct, 'idLabel') || areaIdx > numel(dataStruct.idLabel)
  neuronIds = [];
  return;
end
neuronIds = dataStruct.idLabel{areaIdx}(:);
end

function areaLabel = area_title(brainArea)
% AREA_TITLE - Axis label for the requested area
%
% Variables:
%   brainArea - Area name, or '' when every loaded neuron is included
%
% Returns:
%   areaLabel - Display string

if isempty(brainArea)
  areaLabel = 'all areas';
else
  areaLabel = char(brainArea);
end
end

function [labelNames, labelIds, startS, endS] = bout_label_ids(dataBhv)
% BOUT_LABEL_IDS - Integer id per bout, one id per distinct behavior string
%
% Variables:
%   dataBhv - Bout table with StartTime, Dur, and Name
%
% Goal:
%   Number labels in order of first appearance so new bout vocabularies
%   get an id without a fixed behavior list.
%
% Returns:
%   labelNames - Unique behavior names, first-seen order
%   labelIds   - Id (1..n) for each bout
%   startS     - Bout start (s)
%   endS       - Bout end (s)

names = dataBhv.Name;
if isstring(names)
  names = cellstr(names);
elseif ischar(names)
  names = cellstr(names);
end
names = names(:);
[labelNames, ~, labelIds] = unique(names, 'stable');
startS = dataBhv.StartTime(:);
endS = startS + dataBhv.Dur(:);
end

function hFill = fill_behavior_bouts(ax, startS, endS, faceColor, displayName)
% FILL_BEHAVIOR_BOUTS - Colored rectangles for one behavior
%
% Variables:
%   ax          - Ethogram axes
%   startS      - Bout starts (s) for this label
%   endS        - Bout ends (s)
%   faceColor   - 1x3 RGB
%   displayName - Legend text
%
% Goal:
%   Draw each bout as its own polygon. fill() takes an RGB color; patch(X,Y,C)
%   treats a 1x3 C as colormap indices, which leaves the faces uncolored.
%
% Returns:
%   hFill - Patch handle for the legend

if isempty(startS)
  hFill = fill(ax, nan, nan, faceColor, 'EdgeColor', 'none');
  set(hFill, 'DisplayName', displayName);
  return;
end
% Each column is one rectangle, same layout as session_d2_fill_ethogram_run
patchX = [startS(:), endS(:), endS(:), startS(:)]';
patchY = repmat([0; 0; 1; 1], 1, numel(startS));
hFill = fill(ax, patchX, patchY, faceColor, 'EdgeColor', 'none');
if numel(hFill) > 1
  set(hFill(2:end), 'HandleVisibility', 'off');
  hFill = hFill(1);
end
set(hFill, 'DisplayName', displayName);
end

function report_alignment(dataStruct, subjectName, sessionName, brainArea, nNeurons, ...
    tStart, tEnd, popTime, labelNames)
% REPORT_ALIGNMENT - Print whether spikes and bouts share the ephys clock
%
% Variables:
%   dataStruct  - Loaded session
%   subjectName - Subject folder
%   sessionName - Session folder
%   brainArea   - Area used for popActivity
%   nNeurons    - Neurons included in popActivity
%   tStart      - Plot start (s)
%   tEnd        - Plot end (s)
%   popTime     - Population-activity bin centers (s)
%   labelNames  - Behavior names in legend order

fprintf('\n=== %s / %s ===\n', subjectName, sessionName);
fprintf('Brain area: %s (%d neurons)\n', area_title(brainArea), nNeurons);
fprintf('Plot window: %.3f to %.3f s\n', tStart, tEnd);
if isempty(popTime)
  fprintf('popActivity: no bins\n');
else
  fprintf('popActivity: %d bins (spikes/s), centers %.3f to %.3f s\n', ...
    numel(popTime), popTime(1), popTime(end));
end
fprintf('Spikes: %.3f to %.3f s (%d spikes)\n', ...
  min(dataStruct.spikeTimes), max(dataStruct.spikeTimes), numel(dataStruct.spikeTimes));
boutStart = dataStruct.dataBhv.StartTime(:);
boutEnd = boutStart + dataStruct.dataBhv.Dur(:);
fprintf('Bouts: %.3f to %.3f s (%d bouts)\n', ...
  min(boutStart), max(boutEnd), numel(boutStart));

if isfield(dataStruct, 'alignParams') && ~isempty(dataStruct.alignParams)
  alignParams = dataStruct.alignParams;
  fprintf('Alignment applied (%s, %s)\n', alignParams.procedure, alignParams.filePath);
  fsReportHz = NaN;
  if isfield(alignParams, 'clockMap') && isstruct(alignParams.clockMap) ...
      && isfield(alignParams.clockMap, 'fsHz')
    fsReportHz = alignParams.clockMap.fsHz;
  end
  fprintf('  neural burst %.6f s, camera burst %.6f s, slope %.8f, neural rate %.4f Hz\n', ...
    alignParams.neuralBurstCenterS, alignParams.cameraBurstCenterS, ...
    alignParams.slope, fsReportHz);
else
  fprintf('No alignment file applied. Spike and bout times stay on their recording clocks.\n');
end

fprintf('Behavior labels:\n');
for iLabel = 1:numel(labelNames)
  fprintf('  %d  %s\n', iLabel, labelNames{iLabel});
end
end
