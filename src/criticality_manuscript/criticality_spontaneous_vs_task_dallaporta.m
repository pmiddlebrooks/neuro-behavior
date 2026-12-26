function out = criticality_spontaneous_vs_task_dallaporta(opts)
% CRITICALITY_SPONTANEOUS_VS_TASK_DALLAPORTA - Avalanches vs synchrony
%
% Variables:
%   opts - Optional struct. Missing fields use the defaults below.
%     .subjectName, .taskTypes - Same subject/task selection as
%         criticality_spontaneous_vs_task.m
%     .collectStart, .collectEnd - Analysis range in seconds
%     .avWindow - Nonoverlapping avalanche / synchrony window (s)
%     .corrBinSize - Spike bin width for pairwise correlations (s)
%     .nSyncBins - Number of synchrony bins spanning observed <rho>
%     .brainArea, .brainAreaCombinations, .areasToPlot
%     .powerLawFitMethod - Default 'plfit2023'
%     .plotResults, .saveResults, .useSessionCache, .forceRecompute
%
% Goal:
%   Reassess spontaneous vs task avalanches with Dalla Porta et al. 2026
%   detection settings: independent 5-s windows, per-window mean-ISI bin
%   width, empty-bin threshold, and grouping by mean pairwise correlation.
%   Power-law exponents and DCC use the current plfit2023 pipeline.
%   Spontaneous sessions keep awake epochs only. Task sessions use the
%   full collect range (no engagement split). d2 / PRG are not run.
%
% Returns:
%   out - Struct with sessionResults, plotData, opts, and saved file paths
%
% Usage:
%   out = criticality_spontaneous_vs_task_dallaporta();
%   out = criticality_spontaneous_vs_task_dallaporta(struct('collectEnd', 600));

if nargin < 1 || isempty(opts)
  opts = struct();
end
opts = fill_dallaporta_opts(opts);

setup_criticality_manuscript_paths('criticality_spontaneous_vs_task_dallaporta');
set_manuscript_av_window([]);
paths = get_paths();
[~, plfit2023Path] = resolve_power_law_paths('', opts.plfit2023Path);
opts.plfit2023Path = plfit2023Path;

sessionTypes = order_manuscript_session_types([{'spontaneous'}, opts.taskTypes]);
sessionTable = build_dallaporta_session_table(sessionTypes);
sessionTable = filter_manuscript_session_table_by_subject(sessionTable, opts.subjectName);
if height(sessionTable) == 0
  error('criticality_spontaneous_vs_task_dallaporta:NoSessions', ...
    'No sessions for subject "%s".', char(opts.subjectName));
end

print_dallaporta_run_header(opts, sessionTypes, sessionTable);

sessionResults = repmat(empty_dallaporta_session_result(), height(sessionTable), 1);
for iSess = 1:height(sessionTable)
  sessionType = sessionTable.sessionType{iSess};
  sessionName = sessionTable.sessionName{iSess};
  subjectName = sessionTable.subjectName{iSess};
  fprintf('\n%s\n', repmat('=', 1, 72));
  fprintf('Session %d/%d [%s]: %s\n', iSess, height(sessionTable), sessionType, sessionName);

  sessionResults(iSess).sessionType = sessionType;
  sessionResults(iSess).sessionName = sessionName;
  sessionResults(iSess).subjectName = subjectName;

  cacheFile = dallaporta_session_cache_file(paths, opts, sessionType, subjectName, sessionName);
  if opts.useSessionCache && ~opts.forceRecompute && isfile(cacheFile)
    cached = load(cacheFile, 'sessionResult', 'cacheParams');
    if isfield(cached, 'sessionResult') && isfield(cached, 'cacheParams') ...
        && dallaporta_cache_params_match(cached.cacheParams, opts)
      sessionResults(iSess) = cached.sessionResult;
      fprintf('  Loaded session cache: %s\n', cacheFile);
      print_dallaporta_session_summary(sessionResults(iSess));
      continue;
    end
  end

  try
    sessionResults(iSess) = analyze_dallaporta_session( ...
      sessionType, sessionName, subjectName, opts);
    sessionResults(iSess).success = true;
  catch ME
    sessionResults(iSess).success = false;
    sessionResults(iSess).errorMessage = ME.message;
    fprintf('  Session failed: %s\n', ME.message);
    continue;
  end

  print_dallaporta_session_summary(sessionResults(iSess));
  if opts.useSessionCache
    cacheParams = dallaporta_cache_params(opts);
    sessionResult = sessionResults(iSess); %#ok<NASGU>
    cacheDir = fileparts(cacheFile);
    if ~isfolder(cacheDir)
      mkdir(cacheDir);
    end
    save(cacheFile, 'sessionResult', 'cacheParams', '-v7.3');
  end
end

plotData = aggregate_dallaporta_plot_data(sessionResults, sessionTypes, opts);
out = struct();
out.opts = opts;
out.paths = paths;
out.sessionTypes = sessionTypes;
out.sessionTable = sessionTable;
out.sessionResults = sessionResults;
out.plotData = plotData;
out.figureFiles = {};
out.resultsFile = '';

if opts.plotResults
  out.figureFiles = plot_dallaporta_metrics_vs_synchrony(plotData, sessionTypes, opts, paths);
end
if opts.saveResults
  out.resultsFile = save_dallaporta_results(out, paths, opts);
end

fprintf('\n=== Dalla Porta avalanche analysis done ===\n');
end

function opts = fill_dallaporta_opts(opts)
% FILL_DALLAPORTA_OPTS - Defaults for the Dalla Porta avalanche runner
%
% Variables:
%   opts - User struct; empty collectStart / collectEnd are preserved
%
% Goal:
%   Fill missing analysis, fitting, cache, and plot fields.

if nargin < 1 || isempty(opts)
  opts = struct();
end

preserveCollectStartEmpty = isfield(opts, 'collectStart') && isempty(opts.collectStart);
preserveCollectEndEmpty = isfield(opts, 'collectEnd') && isempty(opts.collectEnd);

defaults = struct();
defaults.subjectName = 'ey9387';
defaults.taskTypes = {'interval'};
defaults.dataSource = 'spikes';
defaults.collectStart = [];
defaults.collectEnd = 120 * 60;
defaults.avWindow = 5;
defaults.corrBinSize = 0.02;
defaults.mexicanHatSigma1 = 0.100;
defaults.mexicanHatSigma2 = 0.400;
defaults.nSyncBins = 30;
defaults.minSpikesPerWindow = 10;
defaults.nMinNeurons = 10;
defaults.brainArea = 'M23M56';
defaults.brainAreaCombinations = default_manuscript_brain_area_combinations();
defaults.areasToPlot = {};
defaults.powerLawFitMethod = 'plfit2023';
defaults.gofThreshold = 0.8;
defaults.compareTailModels = false;
defaults.avalancheDetectionMode = 'meanIsiZero';
defaults.plfit2023Path = '';
defaults.restrictToAwake = true;
defaults.useSessionCache = true;
defaults.forceRecompute = false;
defaults.plotResults = true;
defaults.saveResults = true;
defaults.plotSynchronyHistogram = true;

opts = merge_struct_defaults(opts, defaults);
if preserveCollectStartEmpty
  opts.collectStart = [];
end
if preserveCollectEndEmpty
  opts.collectEnd = [];
end

opts.taskTypes = normalize_dallaporta_task_types(opts.taskTypes);
if isempty(opts.subjectName)
  error('criticality_spontaneous_vs_task_dallaporta:MissingSubject', ...
    'Set subjectName to a subject in the manuscript session lists.');
end
if ~(isscalar(opts.avWindow) && isfinite(opts.avWindow) && opts.avWindow > 0)
  error('avWindow must be a positive scalar (seconds).');
end
if ~(isscalar(opts.nSyncBins) && opts.nSyncBins >= 1)
  error('nSyncBins must be a positive integer.');
end
opts.nSyncBins = round(opts.nSyncBins);
end

function taskTypes = normalize_dallaporta_task_types(taskTypes)
% NORMALIZE_DALLAPORTA_TASK_TYPES - Validate reach / interval / semicircle
allowedTypes = {'reach', 'interval', 'semicircle'};
if isstring(taskTypes)
  taskTypes = cellstr(taskTypes);
elseif ischar(taskTypes)
  taskTypes = {taskTypes};
elseif ~iscell(taskTypes)
  error('taskTypes must be a char, string, or cell array of task names.');
end

normalized = {};
for i = 1:numel(taskTypes)
  if isempty(taskTypes{i})
    continue;
  end
  taskName = lower(strtrim(char(taskTypes{i})));
  if strcmp(taskName, 'spontaneous')
    continue;
  end
  if ~ismember(taskName, allowedTypes)
    error('taskTypes entries must be ''reach'', ''interval'', or ''semicircle''.');
  end
  if ~ismember(taskName, normalized)
    normalized{end + 1} = taskName; %#ok<AGROW>
  end
end
if isempty(normalized)
  error('Set taskTypes to one or more of ''reach'', ''interval'', ''semicircle''.');
end
taskTypes = order_manuscript_session_types(normalized);
end

function sessionTable = build_dallaporta_session_table(sessionTypes)
% BUILD_DALLAPORTA_SESSION_TABLE - Flatten manuscript session lists
sessionTypeCol = {};
sessionNameCol = {};
subjectNameCol = {};
for t = 1:numel(sessionTypes)
  entries = manuscript_sessions_for_type(sessionTypes{t});
  for i = 1:numel(entries)
    sessionTypeCol{end + 1, 1} = sessionTypes{t}; %#ok<AGROW>
    sessionNameCol{end + 1, 1} = entries(i).sessionName; %#ok<AGROW>
    if isfield(entries, 'subjectName')
      subjectNameCol{end + 1, 1} = entries(i).subjectName; %#ok<AGROW>
    else
      subjectNameCol{end + 1, 1} = ''; %#ok<AGROW>
    end
  end
end
sessionTable = table(sessionTypeCol, sessionNameCol, subjectNameCol, ...
  'VariableNames', {'sessionType', 'sessionName', 'subjectName'});
end

function print_dallaporta_run_header(opts, sessionTypes, sessionTable)
% PRINT_DALLAPORTA_RUN_HEADER - Console summary of the planned run
fprintf('\n=== Dalla Porta avalanche analysis ===\n');
fprintf('Subject: %s\n', char(opts.subjectName));
fprintf('Session types: %s\n', strjoin(sessionTypes, ', '));
fprintf('Sessions: %d\n', height(sessionTable));
if isempty(opts.collectStart)
  collectStartPrint = 0;
else
  collectStartPrint = opts.collectStart;
end
if isempty(opts.collectEnd)
  fprintf('Collect window: [%.1f, full] s\n', collectStartPrint);
else
  fprintf('Collect window: [%.1f, %.1f] s\n', collectStartPrint, opts.collectEnd);
end
fprintf('Window: %.3g s nonoverlapping; corr bin %.3g s; %d synchrony bins\n', ...
  opts.avWindow, opts.corrBinSize, opts.nSyncBins);
fprintf('Avalanche bin: per-window mean population ISI; empty-bin threshold\n');
fprintf('Power-law fit: %s\n', opts.powerLawFitMethod);
fprintf('Brain area: %s\n', char(opts.brainArea));
fprintf('Spontaneous: awake epochs only. Tasks: full collect, no engagement split.\n');
end

function sessionResult = analyze_dallaporta_session(sessionType, sessionName, subjectName, opts)
% ANALYZE_DALLAPORTA_SESSION - Window, synchrony, avalanches, and bin fits
%
% Variables:
%   sessionType, sessionName, subjectName - Session identity
%   opts - Filled runner options
%
% Goal:
%   Load one session, tile 5-s windows, compute <rho> and avalanches in
%   each window, then fit power laws in each synchrony bin.

sessionResult = empty_dallaporta_session_result();
sessionResult.sessionType = sessionType;
sessionResult.sessionName = sessionName;
sessionResult.subjectName = subjectName;

loadOpts = neuro_behavior_options;
loadOpts.collectStart = opts.collectStart;
if isempty(loadOpts.collectStart)
  loadOpts.collectStart = 0;
end
loadOpts.collectEnd = opts.collectEnd;
loadArgs = {'opts', loadOpts, 'sessionName', sessionName};
if any(strcmpi(sessionType, {'spontaneous', 'interval', 'semicircle'}))
  loadArgs = [loadArgs, {'subjectName', subjectName}]; %#ok<AGROW>
end
dataStruct = load_session_data(sessionType, opts.dataSource, loadArgs{:});
dataStruct.sessionType = sessionType;
dataStruct.sessionName = sessionName;
dataStruct.subjectName = subjectName;

[dataStruct, areaOk] = apply_manuscript_brain_area_selection( ...
  dataStruct, opts.brainArea, opts.brainAreaCombinations, true);
if ~areaOk
  error('Brain area "%s" is not available in this session.', char(opts.brainArea));
end

collectStart = loadOpts.collectStart;
collectEnd = resolve_dallaporta_collect_end(dataStruct, collectStart, opts.collectEnd);
sessionResult.collectStart = collectStart;
sessionResult.collectEnd = collectEnd;

timeRange = [collectStart, collectEnd];
awakeConfig = struct('restrictToAwake', opts.restrictToAwake);
[awakeSegments, applyAwakeFilter] = resolve_spontaneous_awake_segments( ...
  dataStruct, awakeConfig, timeRange);
if applyAwakeFilter
  segments = awakeSegments;
  if isempty(segments)
    error('Spontaneous session has no awake epochs in [%.1f, %.1f] s.', ...
      collectStart, collectEnd);
  end
else
  segments = struct('start', collectStart, 'end', collectEnd);
end
sessionResult.applyAwakeFilter = applyAwakeFilter;
sessionResult.segments = segments;

windows = tile_dallaporta_windows(segments, opts.avWindow);
sessionResult.nWindowsTiled = numel(windows);
if isempty(windows)
  error('No complete %.3g-s windows in the analysis range.', opts.avWindow);
end

areaIdxList = resolve_dallaporta_area_indices(dataStruct, opts);
if isempty(areaIdxList)
  error('No brain areas meet nMinNeurons = %d.', opts.nMinNeurons);
end

kernel = mexican_hat_kernel(opts.corrBinSize, opts.mexicanHatSigma1, opts.mexicanHatSigma2);
avConfig = make_dallaporta_av_config(opts);

sessionResult.areas = dataStruct.areas(areaIdxList);
sessionResult.areaResults = repmat(empty_dallaporta_area_result(), numel(areaIdxList), 1);

for iArea = 1:numel(areaIdxList)
  areaIdx = areaIdxList(iArea);
  areaName = dataStruct.areas{areaIdx};
  neuronIds = dataStruct.idLabel{areaIdx};
  fprintf('  Area %s: %d neurons, %d windows\n', areaName, numel(neuronIds), numel(windows));

  convMat = convolve_binned_spike_matrix( ...
    dataStruct, neuronIds, timeRange, opts.corrBinSize, kernel);
  corrBinCenters = collectStart + ((1:size(convMat, 1)) - 0.5) * opts.corrBinSize;

  areaResult = empty_dallaporta_area_result();
  areaResult.areaName = areaName;
  areaResult.nNeurons = numel(neuronIds);
  areaResult.windows = repmat(empty_dallaporta_window_result(), numel(windows), 1);

  for iWin = 1:numel(windows)
    winStart = windows(iWin).start;
    winEnd = windows(iWin).end;
    winResult = analyze_dallaporta_window( ...
      dataStruct, neuronIds, winStart, winEnd, convMat, corrBinCenters, ...
      opts, avConfig);
    areaResult.windows(iWin) = winResult;
  end

  areaResult = group_and_fit_dallaporta_sync_bins(areaResult, opts, avConfig);
  sessionResult.areaResults(iArea) = areaResult;
end
end

function collectEnd = resolve_dallaporta_collect_end(dataStruct, collectStart, collectEnd)
% RESOLVE_DALLAPORTA_COLLECT_END - Clip requested end to available spikes
if isempty(collectEnd)
  if isfield(dataStruct, 'spikeTimes') && ~isempty(dataStruct.spikeTimes)
    collectEnd = max(dataStruct.spikeTimes);
  else
    error('collectEnd is empty and session spike times are unavailable.');
  end
end
if isfield(dataStruct, 'spikeTimes') && ~isempty(dataStruct.spikeTimes)
  collectEnd = min(collectEnd, max(dataStruct.spikeTimes));
end
if ~(collectEnd > collectStart)
  error('collectEnd (%.3f) must be greater than collectStart (%.3f).', ...
    collectEnd, collectStart);
end
end

function windows = tile_dallaporta_windows(segments, avWindow)
% TILE_DALLAPORTA_WINDOWS - Nonoverlapping windows inside each segment
%
% Variables:
%   segments - Struct array with .start and .end (s)
%   avWindow - Window length (s)
%
% Goal:
%   Tile each awake / collect segment independently and drop leftover tails.

windows = struct('start', {}, 'end', {});
for iSeg = 1:numel(segments)
  winStart = segments(iSeg).start;
  % 1 ms slack keeps a final window when collectEnd is a few samples short
  while winStart + avWindow <= segments(iSeg).end + 1e-3
    windows(end + 1).start = winStart; %#ok<AGROW>
    windows(end).end = min(winStart + avWindow, segments(iSeg).end);
    winStart = winStart + avWindow;
  end
end
end

function areaIdxList = resolve_dallaporta_area_indices(dataStruct, opts)
% RESOLVE_DALLAPORTA_AREA_INDICES - Areas to analyze after brain-area selection
if isfield(dataStruct, 'areasToTest') && ~isempty(dataStruct.areasToTest)
  candidateIdx = dataStruct.areasToTest(:)';
else
  candidateIdx = 1:numel(dataStruct.areas);
end
if ~isempty(opts.areasToPlot)
  keep = false(size(candidateIdx));
  for i = 1:numel(candidateIdx)
    keep(i) = any(strcmp(dataStruct.areas{candidateIdx(i)}, opts.areasToPlot));
  end
  candidateIdx = candidateIdx(keep);
end

areaIdxList = [];
for i = 1:numel(candidateIdx)
  areaIdx = candidateIdx(i);
  if areaIdx < 1 || areaIdx > numel(dataStruct.areas)
    continue;
  end
  nNeurons = numel(dataStruct.idLabel{areaIdx});
  if nNeurons >= opts.nMinNeurons
    areaIdxList(end + 1) = areaIdx; %#ok<AGROW>
  else
    fprintf('  Skipping %s: %d neurons < nMinNeurons %d\n', ...
      dataStruct.areas{areaIdx}, nNeurons, opts.nMinNeurons);
  end
end
end

function kernel = mexican_hat_kernel(binSize, sigma1, sigma2)
% MEXICAN_HAT_KERNEL - Difference of two zero-mean Gaussians
%
% Variables:
%   binSize - Correlation bin width (s)
%   sigma1, sigma2 - Gaussian SDs (s); paper uses 0.100 and 0.400
%
% Goal:
%   Build the Fontenele / Dalla Porta Mexican-hat kernel on the 20-ms grid.

halfWidth = 4 * max(sigma1, sigma2);
t = (-halfWidth:binSize:halfWidth)';
gauss1 = exp(-(t .^ 2) / (2 * sigma1 ^ 2)) / (sigma1 * sqrt(2 * pi));
gauss2 = exp(-(t .^ 2) / (2 * sigma2 ^ 2)) / (sigma2 * sqrt(2 * pi));
kernel = gauss1 - gauss2;
end

function convMat = convolve_binned_spike_matrix(dataStruct, neuronIds, timeRange, binSize, kernel)
% CONVOLVE_BINNED_SPIKE_MATRIX - 20-ms counts convolved with the Mexican hat
binnedMat = bin_spikes(dataStruct.spikeTimes, dataStruct.spikeClusters, ...
  neuronIds, timeRange, binSize);
convMat = zeros(size(binnedMat));
for iNeuron = 1:size(binnedMat, 2)
  convMat(:, iNeuron) = conv(double(binnedMat(:, iNeuron)), kernel, 'same');
end
end

function avConfig = make_dallaporta_av_config(opts)
% MAKE_DALLAPORTA_AV_CONFIG - mean-ISI / zero-cutoff avalanche config
avConfig = struct();
avConfig.avalancheDetectionMode = 'meanIsiZero';
avConfig.thresholdFlag = 0;
avConfig.avWindow = [];  % detection is already per 5-s window; do not retile
avConfig.powerLawFitMethod = opts.powerLawFitMethod;
avConfig.gofThreshold = opts.gofThreshold;
avConfig.compareTailModels = opts.compareTailModels;
avConfig.plfit2023Path = opts.plfit2023Path;
avConfig.useSubsampling = false;
end

function winResult = analyze_dallaporta_window(dataStruct, neuronIds, winStart, winEnd, ...
    convMat, corrBinCenters, opts, avConfig)
% ANALYZE_DALLAPORTA_WINDOW - Synchrony and avalanches in one 5-s window
%
% Variables:
%   dataStruct - Session spikes
%   neuronIds - Area neuron IDs
%   winStart, winEnd - Window edges (s)
%   convMat, corrBinCenters - Precomputed convolved 20-ms traces
%   opts, avConfig - Detection and fitting settings
%
% Goal:
%   Compute <rho> and detect avalanches independently in this window.
%   Bin width is the mean ISI of the pooled spikes in the window.

winResult = empty_dallaporta_window_result();
winResult.start = winStart;
winResult.end = winEnd;

inPop = ismember(dataStruct.spikeClusters, neuronIds);
inWin = dataStruct.spikeTimes >= winStart & dataStruct.spikeTimes < winEnd;
winResult.nSpikes = nnz(inPop & inWin);
if winResult.nSpikes < opts.minSpikesPerWindow
  winResult.skipReason = 'tooFewSpikes';
  return;
end

binMask = corrBinCenters >= winStart & corrBinCenters < winEnd;
if nnz(binMask) < 3
  winResult.skipReason = 'tooFewCorrBins';
  return;
end
winResult.rho = mean_pairwise_corr_off_diagonal(convMat(binMask, :));
if ~isfinite(winResult.rho)
  winResult.skipReason = 'undefinedRho';
  return;
end

winResult.binSize = population_mean_isi_bin_size( ...
  dataStruct.spikeTimes, dataStruct.spikeClusters, neuronIds, [winStart, winEnd]);
aDataMat = bin_spikes(dataStruct.spikeTimes, dataStruct.spikeClusters, ...
  neuronIds, [winStart, winEnd], winResult.binSize);
[sizes, durations, hasAvalanches] = compute_avalanche_sizes_durations_from_binned( ...
  aDataMat, avConfig);
winResult.hasAvalanches = hasAvalanches;
if hasAvalanches
  winResult.sizes = sizes(:);
  winResult.durations = durations(:);
  winResult.nAvalanches = numel(sizes);
end
winResult.valid = true;
end

function rhoMean = mean_pairwise_corr_off_diagonal(convMat)
% MEAN_PAIRWISE_CORR_OFF_DIAGONAL - Mean pairwise Pearson correlation
%
% Variables:
%   convMat - [nBins x nNeurons] Mexican-hat convolved activity
%
% Goal:
%   Match the paper / notebook: Pearson correlations, mask values >= 0.99
%   (including the diagonal), then average the remaining pairs.

rhoMean = nan;
if size(convMat, 2) < 2 || size(convMat, 1) < 3
  return;
end
corrMat = corrcoef(convMat);
corrMat(corrMat >= 0.99) = nan;
rhoMean = mean(corrMat(:), 'omitnan');
end

function areaResult = group_and_fit_dallaporta_sync_bins(areaResult, opts, avConfig)
% GROUP_AND_FIT_DALLAPORTA_SYNC_BINS - Pool window avalanches by <rho>
%
% Variables:
%   areaResult - Window-level rho, sizes, and durations
%   opts - nSyncBins and fit settings
%   avConfig - Power-law fit config
%
% Goal:
%   Assign valid windows to 30 bins spanning the observed synchrony range,
%   pool avalanches in each bin, and fit tau / alpha / DCC.

validMask = false(numel(areaResult.windows), 1);
rhoVals = nan(numel(areaResult.windows), 1);
for iWin = 1:numel(areaResult.windows)
  validMask(iWin) = areaResult.windows(iWin).valid && isfinite(areaResult.windows(iWin).rho);
  rhoVals(iWin) = areaResult.windows(iWin).rho;
end
areaResult.nValidWindows = nnz(validMask);
areaResult.rho = rhoVals;
if areaResult.nValidWindows < 1
  areaResult.syncBins = empty_dallaporta_sync_bin_result(opts.nSyncBins);
  return;
end

binEdges = synchrony_bin_edges(rhoVals(validMask), opts.nSyncBins);
areaResult.syncBinEdges = binEdges;
areaResult.syncBins = fit_dallaporta_sync_bins(areaResult.windows, validMask, binEdges, avConfig);
end

function binEdges = synchrony_bin_edges(rhoVals, nSyncBins)
% SYNCHRONY_BIN_EDGES - nSyncBins nonoverlapping edges over observed <rho>
rhoMin = min(rhoVals);
rhoMax = max(rhoVals);
if ~(isfinite(rhoMin) && isfinite(rhoMax))
  binEdges = [0, 1];
  return;
end
if rhoMax <= rhoMin
  pad = max(abs(rhoMin) * 0.01, 1e-4);
  binEdges = [rhoMin - pad, rhoMax + pad];
  return;
end
binEdges = linspace(rhoMin, rhoMax, nSyncBins + 1);
end

function syncBins = fit_dallaporta_sync_bins(windows, validMask, binEdges, avConfig)
% FIT_DALLAPORTA_SYNC_BINS - Pool and fit avalanches in each synchrony bin
nBins = numel(binEdges) - 1;
syncBins = empty_dallaporta_sync_bin_result(nBins);
syncBins.binEdges = binEdges;
syncBins.binCenters = (binEdges(1:end-1) + binEdges(2:end)) / 2;

for iBin = 1:nBins
  inBin = false(numel(windows), 1);
  for iWin = 1:numel(windows)
    if ~validMask(iWin)
      continue;
    end
    rhoVal = windows(iWin).rho;
    if iBin < nBins
      inBin(iWin) = rhoVal >= binEdges(iBin) && rhoVal < binEdges(iBin + 1);
    else
      inBin(iWin) = rhoVal >= binEdges(iBin) && rhoVal <= binEdges(iBin + 1);
    end
  end

  sizes = [];
  durations = [];
  rhoInBin = [];
  for iWin = find(inBin)'
    rhoInBin(end + 1, 1) = windows(iWin).rho; %#ok<AGROW>
    if windows(iWin).hasAvalanches
      sizes = [sizes; windows(iWin).sizes(:)]; %#ok<AGROW>
      durations = [durations; windows(iWin).durations(:)]; %#ok<AGROW>
    end
  end

  syncBins.nWindows(iBin) = nnz(inBin);
  syncBins.nAvalanches(iBin) = numel(sizes);
  if ~isempty(rhoInBin)
    syncBins.meanRho(iBin) = mean(rhoInBin);
  end
  syncBins.sizes{iBin} = sizes;
  syncBins.durations{iBin} = durations;
  if numel(sizes) < 2 || numel(durations) < 2
    continue;
  end

  try
    plMetrics = avalanche_power_law_metrics(sizes, durations, avConfig);
  catch
    continue;
  end
  syncBins.tau(iBin) = plMetrics.tau;
  syncBins.alpha(iBin) = plMetrics.alpha;
  syncBins.paramSD(iBin) = plMetrics.paramSD;
  if isfinite(plMetrics.tau) && plMetrics.tau > 1
    syncBins.dcc(iBin) = distance_to_criticality(plMetrics.tau, plMetrics.alpha, plMetrics.paramSD);
  end
  syncBins.decades(iBin) = plMetrics.decades;
end
end

function plotData = aggregate_dallaporta_plot_data(sessionResults, sessionTypes, opts)
% AGGREGATE_DALLAPORTA_PLOT_DATA - Session curves and type-level summaries
plotData = struct();
plotData.sessionTypes = sessionTypes;
plotData.areas = {};
for iSess = 1:numel(sessionResults)
  if ~sessionResults(iSess).success
    continue;
  end
  plotData.areas = union(plotData.areas, sessionResults(iSess).areas, 'stable');
end
if ~isempty(opts.areasToPlot)
  plotData.areas = intersect(plotData.areas, opts.areasToPlot, 'stable');
elseif ~isempty(opts.brainArea)
  plotData.areas = intersect(plotData.areas, {char(opts.brainArea)}, 'stable');
end

plotData.byType = struct();
for iType = 1:numel(sessionTypes)
  typeKey = matlab.lang.makeValidName(sessionTypes{iType});
  plotData.byType.(typeKey) = struct();
  for iArea = 1:numel(plotData.areas)
    areaName = plotData.areas{iArea};
    areaKey = matlab.lang.makeValidName(areaName);
    plotData.byType.(typeKey).(areaKey) = collect_dallaporta_type_area_curves( ...
      sessionResults, sessionTypes{iType}, areaName, opts);
  end
end
end

function typeArea = collect_dallaporta_type_area_curves(sessionResults, sessionType, areaName, opts)
% COLLECT_DALLAPORTA_TYPE_AREA_CURVES - Overlay curves and shared-bin summary
typeArea = struct();
typeArea.sessionNames = {};
typeArea.sessionCurves = {};
typeArea.rhoAll = [];
typeArea.sharedBinEdges = [];
typeArea.sharedBinCenters = [];
typeArea.meanDcc = [];
typeArea.semDcc = [];
typeArea.meanTau = [];
typeArea.semTau = [];
typeArea.meanAlpha = [];
typeArea.semAlpha = [];
typeArea.nSessionsPerBin = [];

sessionFits = {};
for iSess = 1:numel(sessionResults)
  sess = sessionResults(iSess);
  if ~sess.success || ~strcmp(sess.sessionType, sessionType)
    continue;
  end
  areaIdx = find(strcmp(sess.areas, areaName), 1);
  if isempty(areaIdx)
    continue;
  end
  areaResult = sess.areaResults(areaIdx);
  typeArea.sessionNames{end + 1, 1} = sess.sessionName; %#ok<AGROW>
  typeArea.sessionCurves{end + 1, 1} = areaResult.syncBins; %#ok<AGROW>
  validRho = areaResult.rho(isfinite(areaResult.rho));
  typeArea.rhoAll = [typeArea.rhoAll; validRho(:)]; %#ok<AGROW>
  sessionFits{end + 1} = areaResult; %#ok<AGROW>
end

if isempty(typeArea.rhoAll)
  return;
end

sharedEdges = synchrony_bin_edges(typeArea.rhoAll, opts.nSyncBins);
nBins = numel(sharedEdges) - 1;
dccMat = nan(numel(sessionFits), nBins);
tauMat = nan(numel(sessionFits), nBins);
alphaMat = nan(numel(sessionFits), nBins);
avConfig = make_dallaporta_av_config(opts);
for iSess = 1:numel(sessionFits)
  validMask = false(numel(sessionFits{iSess}.windows), 1);
  for iWin = 1:numel(sessionFits{iSess}.windows)
    validMask(iWin) = sessionFits{iSess}.windows(iWin).valid ...
      && isfinite(sessionFits{iSess}.windows(iWin).rho);
  end
  sharedBins = fit_dallaporta_sync_bins( ...
    sessionFits{iSess}.windows, validMask, sharedEdges, avConfig);
  dccMat(iSess, :) = sharedBins.dcc;
  tauMat(iSess, :) = sharedBins.tau;
  alphaMat(iSess, :) = sharedBins.alpha;
end

typeArea.sharedBinEdges = sharedEdges;
typeArea.sharedBinCenters = (sharedEdges(1:end-1) + sharedEdges(2:end)) / 2;
typeArea.meanDcc = mean(dccMat, 1, 'omitnan');
typeArea.semDcc = std(dccMat, 0, 1, 'omitnan') ./ sqrt(sum(isfinite(dccMat), 1));
typeArea.meanTau = mean(tauMat, 1, 'omitnan');
typeArea.semTau = std(tauMat, 0, 1, 'omitnan') ./ sqrt(sum(isfinite(tauMat), 1));
typeArea.meanAlpha = mean(alphaMat, 1, 'omitnan');
typeArea.semAlpha = std(alphaMat, 0, 1, 'omitnan') ./ sqrt(sum(isfinite(alphaMat), 1));
typeArea.nSessionsPerBin = sum(isfinite(dccMat), 1);
typeArea.semDcc(~isfinite(typeArea.semDcc)) = 0;
typeArea.semTau(~isfinite(typeArea.semTau)) = 0;
typeArea.semAlpha(~isfinite(typeArea.semAlpha)) = 0;
end

function figureFiles = plot_dallaporta_metrics_vs_synchrony(plotData, sessionTypes, opts, paths)
% PLOT_DALLAPORTA_METRICS_VS_SYNCHRONY - DCC / tau / alpha vs <rho>
figureFiles = {};
if isempty(plotData.areas)
  fprintf('No areas available for plotting.\n');
  return;
end

plotConfig = fill_manuscript_plot_config();
plotConfig.fileTag = dallaporta_file_tag(opts);
outDir = fullfile(paths.dropPath, 'criticality_manuscript');
if ~isfolder(outDir)
  mkdir(outDir);
end

metricNames = {'dcc', 'tau', 'alpha'};
metricLabels = {'DCC', 'tau', 'alpha'};
nTypes = numel(sessionTypes);

for iArea = 1:numel(plotData.areas)
  areaName = plotData.areas{iArea};
  areaKey = matlab.lang.makeValidName(areaName);
  fig = figure('Color', 'w', 'Name', sprintf('Dalla Porta %s', areaName));
  tiledlayout(fig, numel(metricNames), nTypes, 'Padding', 'compact', 'TileSpacing', 'compact');

  for iMetric = 1:numel(metricNames)
    for iType = 1:nTypes
      ax = nexttile;
      hold(ax, 'on');
      typeKey = matlab.lang.makeValidName(sessionTypes{iType});
      typeArea = plotData.byType.(typeKey).(areaKey);
      typeColor = colors_for_tasks(sessionTypes{iType});
      plot_dallaporta_session_overlays(ax, typeArea, metricNames{iMetric}, typeColor);
      plot_dallaporta_type_summary(ax, typeArea, metricNames{iMetric}, typeColor);
      apply_manuscript_axes_style(ax, plotConfig, '<\rho>', metricLabels{iMetric}, ...
        sprintf('%s | %s', sessionTypes{iType}, areaName));
      apply_dallaporta_metric_ylim(ax, typeArea, metricNames{iMetric});
    end
  end

  figBase = prepend_manuscript_plot_file_tag( ...
    sprintf('metrics_vs_sync_%s', areaKey), plotConfig);
  figFile = fullfile(outDir, [figBase, '.png']);
  exportgraphics(fig, figFile, 'Resolution', 150);
  close(fig);
  figureFiles{end + 1} = figFile; %#ok<AGROW>
  fprintf('Saved %s\n', figFile);

  if opts.plotSynchronyHistogram
    histFig = figure('Color', 'w', 'Name', sprintf('Synchrony %s', areaName));
    tiledlayout(histFig, 1, nTypes, 'Padding', 'compact', 'TileSpacing', 'compact');
    for iType = 1:nTypes
      ax = nexttile;
      typeKey = matlab.lang.makeValidName(sessionTypes{iType});
      typeArea = plotData.byType.(typeKey).(areaKey);
      if ~isempty(typeArea.rhoAll)
        histogram(ax, typeArea.rhoAll, opts.nSyncBins, ...
          'FaceColor', colors_for_tasks(sessionTypes{iType}), 'EdgeColor', 'none');
      end
      apply_manuscript_axes_style(ax, plotConfig, '<\rho>', 'Window count', sessionTypes{iType});
    end
    histBase = prepend_manuscript_plot_file_tag( ...
      sprintf('sync_hist_%s', areaKey), plotConfig);
    histFile = fullfile(outDir, [histBase, '.png']);
    exportgraphics(histFig, histFile, 'Resolution', 150);
    close(histFig);
    figureFiles{end + 1} = histFile; %#ok<AGROW>
    fprintf('Saved %s\n', histFile);
  end
end
end

function plot_dallaporta_session_overlays(ax, typeArea, metricName, typeColor)
% PLOT_DALLAPORTA_SESSION_OVERLAYS - Thin session curves vs synchrony
overlayColor = typeColor * 0.55 + 0.45;
for iSess = 1:numel(typeArea.sessionCurves)
  syncBins = typeArea.sessionCurves{iSess};
  if isempty(syncBins) || ~isfield(syncBins, metricName)
    continue;
  end
  xVals = syncBins.meanRho;
  yVals = syncBins.(metricName);
  keep = isfinite(xVals) & isfinite(yVals);
  if ~any(keep)
    continue;
  end
  plot(ax, xVals(keep), yVals(keep), '-', 'Color', overlayColor, ...
    'LineWidth', 1.0, 'HandleVisibility', 'off');
end
end

function plot_dallaporta_type_summary(ax, typeArea, metricName, typeColor)
% PLOT_DALLAPORTA_TYPE_SUMMARY - Mean +/- SEM across sessions on shared bins
switch metricName
  case 'dcc'
    meanVals = typeArea.meanDcc;
    semVals = typeArea.semDcc;
  case 'tau'
    meanVals = typeArea.meanTau;
    semVals = typeArea.semTau;
  otherwise
    meanVals = typeArea.meanAlpha;
    semVals = typeArea.semAlpha;
end
if isempty(meanVals)
  return;
end
xVals = typeArea.sharedBinCenters;
keep = isfinite(xVals) & isfinite(meanVals);
if ~any(keep)
  return;
end
errorbar(ax, xVals(keep), meanVals(keep), semVals(keep), 'o-', ...
  'Color', typeColor, 'MarkerFaceColor', typeColor, 'LineWidth', 1.8, ...
  'MarkerSize', 5, 'CapSize', 6);
end

function apply_dallaporta_metric_ylim(ax, typeArea, metricName)
% APPLY_DALLAPORTA_METRIC_YLIM - Keep one failed fit from flattening the axis
yVals = [];
for iSess = 1:numel(typeArea.sessionCurves)
  syncBins = typeArea.sessionCurves{iSess};
  if isempty(syncBins) || ~isfield(syncBins, metricName)
    continue;
  end
  yVals = [yVals; syncBins.(metricName)(:)]; %#ok<AGROW>
end
switch metricName
  case 'dcc'
    yVals = [yVals; typeArea.meanDcc(:)];
  case 'tau'
    yVals = [yVals; typeArea.meanTau(:)];
  otherwise
    yVals = [yVals; typeArea.meanAlpha(:)];
end
yVals = yVals(isfinite(yVals));
if numel(yVals) < 2
  return;
end
ySorted = sort(yVals);
hiIdx = max(1, min(numel(ySorted), ceil(0.98 * numel(ySorted))));
yHi = ySorted(hiIdx);
yLo = min(yVals);
if ~(isfinite(yHi) && yHi > yLo)
  return;
end
pad = 0.08 * (yHi - yLo);
ylim(ax, [yLo - pad, yHi + pad]);
end

function resultsFile = save_dallaporta_results(out, paths, opts)
% SAVE_DALLAPORTA_RESULTS - Write session and plot structs
outDir = fullfile(paths.dropPath, 'criticality_manuscript');
if ~isfolder(outDir)
  mkdir(outDir);
end
resultsFile = fullfile(outDir, [dallaporta_file_tag(opts), '_results.mat']);
save(resultsFile, 'out', '-v7.3');
fprintf('Saved results: %s\n', resultsFile);
end

function fileTag = dallaporta_file_tag(opts)
% DALLAPORTA_FILE_TAG - Filename stem for this subject / task set
taskTag = strjoin(cellfun(@(t) matlab.lang.makeValidName(char(t)), ...
  opts.taskTypes, 'UniformOutput', false), '_');
fileTag = sprintf('spont_vs_%s_%s_dallaporta', taskTag, ...
  matlab.lang.makeValidName(char(opts.subjectName)));
end

function cacheFile = dallaporta_session_cache_file(paths, opts, sessionType, subjectName, sessionName)
% DALLAPORTA_SESSION_CACHE_FILE - Per-session cache path
cacheDir = fullfile(paths.dropPath, 'criticality_manuscript', 'dallaporta_cache', ...
  matlab.lang.makeValidName(char(opts.subjectName)));
fileName = sprintf('%s_%s_%s.mat', ...
  matlab.lang.makeValidName(sessionType), ...
  matlab.lang.makeValidName(subjectName), ...
  matlab.lang.makeValidName(sessionName));
cacheFile = fullfile(cacheDir, fileName);
end

function cacheParams = dallaporta_cache_params(opts)
% DALLAPORTA_CACHE_PARAMS - Settings that must match to reuse a cache file
cacheParams = struct();
cacheParams.collectStart = opts.collectStart;
cacheParams.collectEnd = opts.collectEnd;
cacheParams.avWindow = opts.avWindow;
cacheParams.corrBinSize = opts.corrBinSize;
cacheParams.mexicanHatSigma1 = opts.mexicanHatSigma1;
cacheParams.mexicanHatSigma2 = opts.mexicanHatSigma2;
cacheParams.nSyncBins = opts.nSyncBins;
cacheParams.minSpikesPerWindow = opts.minSpikesPerWindow;
cacheParams.nMinNeurons = opts.nMinNeurons;
cacheParams.brainArea = opts.brainArea;
cacheParams.powerLawFitMethod = opts.powerLawFitMethod;
cacheParams.restrictToAwake = opts.restrictToAwake;
end

function tf = dallaporta_cache_params_match(cachedParams, opts)
% DALLAPORTA_CACHE_PARAMS_MATCH - True when cached settings match this run
tf = isequaln(cachedParams, dallaporta_cache_params(opts));
end

function print_dallaporta_session_summary(sessionResult)
% PRINT_DALLAPORTA_SESSION_SUMMARY - Windows, rho range, and valid DCC bins
if ~sessionResult.success
  fprintf('  Unsuccessful session.\n');
  return;
end
fprintf('  Collect [%.1f, %.1f] s; tiled windows: %d; awake filter: %d\n', ...
  sessionResult.collectStart, sessionResult.collectEnd, ...
  sessionResult.nWindowsTiled, sessionResult.applyAwakeFilter);
for iArea = 1:numel(sessionResult.areaResults)
  areaResult = sessionResult.areaResults(iArea);
  rhoVals = areaResult.rho(isfinite(areaResult.rho));
  nValidDcc = 0;
  if isfield(areaResult, 'syncBins') && isfield(areaResult.syncBins, 'dcc')
    nValidDcc = nnz(isfinite(areaResult.syncBins.dcc));
  end
  if isempty(rhoVals)
    fprintf('  %s: %d valid windows; no finite <rho>; %d DCC bins\n', ...
      areaResult.areaName, areaResult.nValidWindows, nValidDcc);
  else
    fprintf('  %s: %d valid windows; <rho> [%.3f, %.3f]; %d DCC bins\n', ...
      areaResult.areaName, areaResult.nValidWindows, min(rhoVals), max(rhoVals), nValidDcc);
  end
end
end

function sessionResult = empty_dallaporta_session_result()
% EMPTY_DALLAPORTA_SESSION_RESULT - Placeholder session struct
sessionResult = struct();
sessionResult.sessionType = '';
sessionResult.sessionName = '';
sessionResult.subjectName = '';
sessionResult.success = false;
sessionResult.errorMessage = '';
sessionResult.collectStart = nan;
sessionResult.collectEnd = nan;
sessionResult.applyAwakeFilter = false;
sessionResult.segments = struct('start', {}, 'end', {});
sessionResult.nWindowsTiled = 0;
sessionResult.areas = {};
sessionResult.areaResults = empty_dallaporta_area_result();
sessionResult.areaResults = sessionResult.areaResults([]);
end

function areaResult = empty_dallaporta_area_result()
% EMPTY_DALLAPORTA_AREA_RESULT - Placeholder area struct
areaResult = struct();
areaResult.areaName = '';
areaResult.nNeurons = 0;
areaResult.nValidWindows = 0;
areaResult.rho = [];
areaResult.windows = empty_dallaporta_window_result();
areaResult.windows = areaResult.windows([]);
areaResult.syncBinEdges = [];
areaResult.syncBins = empty_dallaporta_sync_bin_result(0);
end

function winResult = empty_dallaporta_window_result()
% EMPTY_DALLAPORTA_WINDOW_RESULT - Placeholder window struct
winResult = struct();
winResult.start = nan;
winResult.end = nan;
winResult.valid = false;
winResult.skipReason = '';
winResult.nSpikes = 0;
winResult.rho = nan;
winResult.binSize = nan;
winResult.hasAvalanches = false;
winResult.sizes = [];
winResult.durations = [];
winResult.nAvalanches = 0;
end

function syncBins = empty_dallaporta_sync_bin_result(nBins)
% EMPTY_DALLAPORTA_SYNC_BIN_RESULT - NaN-filled synchrony-bin metrics
if nargin < 1 || isempty(nBins)
  nBins = 0;
end
syncBins = struct();
syncBins.binEdges = [];
syncBins.binCenters = nan(1, nBins);
syncBins.meanRho = nan(1, nBins);
syncBins.nWindows = zeros(1, nBins);
syncBins.nAvalanches = zeros(1, nBins);
syncBins.tau = nan(1, nBins);
syncBins.alpha = nan(1, nBins);
syncBins.paramSD = nan(1, nBins);
syncBins.dcc = nan(1, nBins);
syncBins.decades = nan(1, nBins);
syncBins.sizes = cell(1, nBins);
syncBins.durations = cell(1, nBins);
end
