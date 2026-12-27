function sessionResult = session_av_dallaporta(sessionType, sessionName, subjectName, opts)
% SESSION_AV_DALLAPORTA - Dalla Porta avalanche analysis for one session
%
% Variables:
%   sessionType - 'spontaneous', 'interval', 'reach', or 'semicircle'
%   sessionName - Session identifier
%   subjectName - Subject identifier; '' is allowed for reach
%   opts - Optional analysis settings. Missing fields use defaults:
%     dataSource, collectStart, collectEnd, avWindow, corrBinSize,
%     mexicanHatSigma1, mexicanHatSigma2, nSyncBins, minSpikesPerWindow,
%     nMinNeurons, brainArea, brainAreaCombinations, areasToPlot,
%     powerLawFitMethod, sizeFitMin, sizeFitMax, durFitMin, durFitMax,
%     gofThreshold, compareTailModels, plfit2023Path, restrictToAwake,
%     plotResults, saveResults, plotSynchronyHistogram
%   sessionResult - Session struct with window rho, avalanches, and
%     synchrony-bin tau / alpha / DCC
%
% Goal:
%   Load one session, tile nonoverlapping windows, compute mean pairwise
%   correlation and avalanches in each window, then fit power laws in
%   each synchrony bin. Set opts.plotResults true to draw session
%   DCC / tau / alpha vs synchrony. The population wrapper
%   criticality_spontaneous_vs_task_dallaporta.m calls this with
%   plotResults false.

if nargin < 3
  error('session_av_dallaporta:MissingInputs', ...
    'Provide sessionType, sessionName, and subjectName.');
end
if nargin < 4 || isempty(opts)
  opts = struct();
end

setup_criticality_manuscript_paths('session_av_dallaporta');
paths = get_paths();
set_manuscript_av_window([]);
opts = fill_session_av_dallaporta_opts(opts);

sessionResult = empty_dallaporta_session_result();
sessionResult.sessionType = char(sessionType);
sessionResult.sessionName = char(sessionName);
sessionResult.subjectName = char(subjectName);

loadOpts = neuro_behavior_options;
loadOpts.collectStart = opts.collectStart;
if isempty(loadOpts.collectStart)
  loadOpts.collectStart = 0;
end
loadOpts.collectEnd = opts.collectEnd;
loadArgs = {'opts', loadOpts, 'sessionName', sessionName};
if any(strcmpi(sessionType, {'spontaneous', 'interval', 'semicircle'}))
  loadArgs = [loadArgs, {'subjectName', subjectName}];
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

sessionResult.success = true;
sessionResult.figureFiles = {};
print_dallaporta_session_summary(sessionResult);

if opts.plotResults
  sessionResult.figureFiles = plot_session_av_dallaporta(sessionResult, opts, paths);
end
end

function opts = fill_session_av_dallaporta_opts(opts)
% FILL_SESSION_AV_DALLAPORTA_OPTS - Defaults for one-session analysis
%
% Variables:
%   opts - User-supplied settings; missing fields are filled
%
% Goal:
%   Match the population-wrapper defaults so a standalone call and a
%   wrapper call use the same detection and fitting settings.

if ~isstruct(opts)
  error('opts must be a struct.');
end

opts = set_default_opt(opts, 'dataSource', 'spikes');
opts = set_default_opt(opts, 'collectStart', []);
opts = set_default_opt(opts, 'collectEnd', 180 * 60);
opts = set_default_opt(opts, 'avWindow', 10);
opts = set_default_opt(opts, 'corrBinSize', 0.04);
opts = set_default_opt(opts, 'mexicanHatSigma1', 0.100);
opts = set_default_opt(opts, 'mexicanHatSigma2', 0.400);
opts = set_default_opt(opts, 'nSyncBins', 30);
opts = set_default_opt(opts, 'minSpikesPerWindow', 10);
opts = set_default_opt(opts, 'nMinNeurons', 10);
opts = set_default_opt(opts, 'brainArea', 'M23M56');
opts = set_default_opt(opts, 'brainAreaCombinations', default_manuscript_brain_area_combinations());
opts = set_default_opt(opts, 'areasToPlot', {});
opts = set_default_opt(opts, 'powerLawFitMethod', 'plfit2023');
opts = set_default_opt(opts, 'sizeFitMin', 3);
opts = set_default_opt(opts, 'sizeFitMax', 35);
opts = set_default_opt(opts, 'durFitMin', 2);
opts = set_default_opt(opts, 'durFitMax', 18);
opts = set_default_opt(opts, 'gofThreshold', 0.8);
opts = set_default_opt(opts, 'compareTailModels', false);
opts = set_default_opt(opts, 'plfit2023Path', '');
opts = set_default_opt(opts, 'restrictToAwake', false);
opts = set_default_opt(opts, 'plotResults', true);
opts = set_default_opt(opts, 'saveResults', true);
opts = set_default_opt(opts, 'plotSynchronyHistogram', true);

if ~(isscalar(opts.avWindow) && isfinite(opts.avWindow) && opts.avWindow > 0)
  error('avWindow must be a positive scalar (seconds).');
end
if ~(isscalar(opts.nSyncBins) && opts.nSyncBins >= 1)
  error('nSyncBins must be a positive integer.');
end
opts.nSyncBins = round(opts.nSyncBins);
opts.powerLawFitMethod = normalize_dallaporta_fit_method(opts.powerLawFitMethod);
if strcmp(opts.powerLawFitMethod, 'dallaporta')
  if ~(opts.sizeFitMin < opts.sizeFitMax && opts.durFitMin < opts.durFitMax)
    error('Dalla Porta fit bounds must satisfy sizeFitMin < sizeFitMax and durFitMin < durFitMax.');
  end
end
if strcmpi(opts.powerLawFitMethod, 'plfit2023')
  [~, plfit2023Path] = resolve_power_law_paths('', opts.plfit2023Path);
  opts.plfit2023Path = plfit2023Path;
end
end

function opts = set_default_opt(opts, fieldName, defaultValue)
% SET_DEFAULT_OPT - Fill one missing opts field
% Keep explicit false / 0 / [] when the field is already present.
if ~isfield(opts, fieldName)
  opts.(fieldName) = defaultValue;
end
end

function fitMethod = normalize_dallaporta_fit_method(fitMethod)
% NORMALIZE_DALLAPORTA_FIT_METHOD - Accept current or paper fit names
fitMethod = lower(strtrim(char(fitMethod)));
if any(strcmp(fitMethod, {'dallaporta', 'paper', 'mle'}))
  fitMethod = 'dallaporta';
  return;
end
if strcmp(fitMethod, 'plfit2023')
  return;
end
error(['powerLawFitMethod must be ''plfit2023'' (current pipeline) or ', ...
  '''dallaporta'' (paper MLE). Got "%s".'], fitMethod);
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
avConfig.avWindow = [];  % detection is already per window; do not retile
avConfig.powerLawFitMethod = opts.powerLawFitMethod;
avConfig.gofThreshold = opts.gofThreshold;
avConfig.compareTailModels = opts.compareTailModels;
avConfig.plfit2023Path = opts.plfit2023Path;
avConfig.sizeFitMin = opts.sizeFitMin;
avConfig.sizeFitMax = opts.sizeFitMax;
avConfig.durFitMin = opts.durFitMin;
avConfig.durFitMax = opts.durFitMax;
avConfig.useSubsampling = false;
end

function winResult = analyze_dallaporta_window(dataStruct, neuronIds, winStart, winEnd, ...
    convMat, corrBinCenters, opts, avConfig)
% ANALYZE_DALLAPORTA_WINDOW - Synchrony and avalanches in one window
%
% Variables:
%   dataStruct - Session spikes
%   neuronIds - Area neuron IDs
%   winStart, winEnd - Window edges (s)
%   convMat, corrBinCenters - Precomputed convolved correlation traces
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
%   Assign valid windows to bins spanning the observed synchrony range,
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
    plMetrics = fit_dallaporta_bin_metrics(sizes, durations, avConfig);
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

function plMetrics = fit_dallaporta_bin_metrics(sizes, durations, avConfig)
% FIT_DALLAPORTA_BIN_METRICS - Dispatch current or paper power-law fits
%
% Variables:
%   sizes, durations - Pooled avalanches in one synchrony bin
%   avConfig - powerLawFitMethod and optional paper fit bounds
%
% Goal:
%   plfit2023 keeps the current estimated-range pipeline. dallaporta uses
%   the paper's discrete MLE on fixed [xmin, xmax] bounds.

fitMethod = 'plfit2023';
if isfield(avConfig, 'powerLawFitMethod') && ~isempty(avConfig.powerLawFitMethod)
  fitMethod = lower(strtrim(char(avConfig.powerLawFitMethod)));
end
if strcmp(fitMethod, 'dallaporta')
  plMetrics = fit_dallaporta_paper_metrics(sizes, durations, avConfig);
else
  plMetrics = avalanche_power_law_metrics(sizes, durations, avConfig);
end
end

function plMetrics = fit_dallaporta_paper_metrics(sizes, durations, avConfig)
% FIT_DALLAPORTA_PAPER_METRICS - Fixed-bound MLE and <S>(T) scaling
%
% Variables:
%   sizes, durations - Avalanche samples
%   avConfig - sizeFitMin/Max and durFitMin/Max (paper defaults 3/35, 2/18)
%
% Goal:
%   Match Dalla Porta et al. 2026: discrete MLE on truncated integer
%   power laws, then fit <S>(T) ~ T^gamma on the duration fit range.

plMetrics = struct('tau', nan, 'alpha', nan, 'paramSD', nan, 'decades', nan, ...
  'minavS', nan, 'maxavS', nan, 'minavD', nan, 'maxavD', nan);

sizeMin = 3;
sizeMax = 35;
durMin = 2;
durMax = 18;
if isfield(avConfig, 'sizeFitMin') && isfinite(avConfig.sizeFitMin)
  sizeMin = avConfig.sizeFitMin;
end
if isfield(avConfig, 'sizeFitMax') && isfinite(avConfig.sizeFitMax)
  sizeMax = avConfig.sizeFitMax;
end
if isfield(avConfig, 'durFitMin') && isfinite(avConfig.durFitMin)
  durMin = avConfig.durFitMin;
end
if isfield(avConfig, 'durFitMax') && isfinite(avConfig.durFitMax)
  durMax = avConfig.durFitMax;
end

plMetrics.minavS = sizeMin;
plMetrics.maxavS = sizeMax;
plMetrics.minavD = durMin;
plMetrics.maxavD = durMax;
plMetrics.tau = discrete_truncated_power_law_mle(sizes, sizeMin, sizeMax);
plMetrics.alpha = discrete_truncated_power_law_mle(durations, durMin, durMax);
if sizeMin > 0 && sizeMax > sizeMin
  plMetrics.decades = log10(sizeMax / sizeMin);
end
plMetrics.paramSD = fit_dallaporta_size_given_duration(sizes, durations, durMin, durMax);
end

function tau = discrete_truncated_power_law_mle(values, xmin, xmax)
% DISCRETE_TRUNCATED_POWER_LAW_MLE - Paper MLE for integer avalanches
%
% Variables:
%   values - Avalanche sizes or durations
%   xmin, xmax - Inclusive truncated fit range
%
% Goal:
%   Maximize the discrete truncated power-law likelihood used in the
%   Dalla Porta notebook: tau in [1, 5], refined to 1e-3.

tau = nan;
if nargin < 3 || ~(isfinite(xmin) && isfinite(xmax) && xmax >= xmin)
  return;
end

z = round(values(:));
z = z(isfinite(z) & z >= xmin & z <= xmax);
nZ = numel(z);
if nZ < 2
  return;
end

allZ = (xmin:xmax)';
sumLogZ = sum(log(z));
tauRange = [1, 5];
nIterations = 3;
taus = [];
tauIdx = 1;

for iIteration = 1:nIterations
  spacing = 10^(-iIteration);
  if iIteration == 1
    taus = tauRange(1):spacing:tauRange(2);
  elseif tauIdx <= 1
    taus = taus(1):spacing:taus(min(2, numel(taus)));
  elseif tauIdx >= numel(taus)
    taus = taus(max(1, numel(taus) - 1)):spacing:taus(end);
  else
    taus = taus(tauIdx - 1):spacing:taus(tauIdx + 1);
  end

  % L(tau) = -n log(sum_{x=xmin}^{xmax} x^{-tau}) - tau sum(log z)
  logNorm = log(sum(allZ .^ (-taus), 1));
  logLik = -nZ * logNorm - taus * sumLogZ;
  [~, tauIdx] = max(logLik);
end

tau = taus(tauIdx);
end

function gammaHat = fit_dallaporta_size_given_duration(sizes, durations, durMin, durMax)
% FIT_DALLAPORTA_SIZE_GIVEN_DURATION - Slope of <S>(T) on the duration range
%
% Variables:
%   sizes, durations - Paired avalanche samples
%   durMin, durMax - Duration bounds used for the paper alpha fit
%
% Goal:
%   Estimate 1/(sigma nu z) by fitting log10(<S>) vs log10(T).

gammaHat = nan;
sizes = sizes(:);
durations = durations(:);
keep = isfinite(sizes) & isfinite(durations) & sizes > 0 & durations > 0 ...
  & durations >= durMin & durations <= durMax;
sizes = sizes(keep);
durations = durations(keep);
if numel(sizes) < 2
  return;
end

uniqueDur = unique(durations);
if numel(uniqueDur) < 2
  return;
end
meanSize = zeros(size(uniqueDur));
for iDur = 1:numel(uniqueDur)
  meanSize(iDur) = mean(sizes(durations == uniqueDur(iDur)));
end
validMean = isfinite(meanSize) & meanSize > 0;
if nnz(validMean) < 2
  return;
end

coeff = polyfit(log10(uniqueDur(validMean)), log10(meanSize(validMean)), 1);
gammaHat = coeff(1);
end

function figureFiles = plot_session_av_dallaporta(sessionResult, opts, paths)
% PLOT_SESSION_AV_DALLAPORTA - Session DCC / tau / alpha vs synchrony
%
% Variables:
%   sessionResult - One-session analysis output
%   opts - Plot and save settings
%   paths - dropPath for saved figures
%
% Goal:
%   Draw this session's metrics against mean pairwise correlation.

figureFiles = {};
if ~sessionResult.success || isempty(sessionResult.areaResults)
  fprintf('No session results available for plotting.\n');
  return;
end

plotConfig = fill_manuscript_plot_config();
plotConfig.fileTag = session_av_dallaporta_file_tag(sessionResult, opts);
outDir = fullfile(paths.dropPath, 'criticality_manuscript');
if opts.saveResults && ~isfolder(outDir)
  mkdir(outDir);
end

metricNames = {'dcc', 'tau', 'alpha'};
metricLabels = {'DCC', 'tau', 'alpha'};
typeColor = colors_for_tasks(sessionResult.sessionType);

for iArea = 1:numel(sessionResult.areaResults)
  areaResult = sessionResult.areaResults(iArea);
  areaName = areaResult.areaName;
  areaKey = matlab.lang.makeValidName(areaName);
  fig = figure('Color', 'w', 'Name', sprintf('Session Dalla Porta %s', areaName));
  tiledlayout(fig, numel(metricNames), 1, 'Padding', 'compact', 'TileSpacing', 'compact');

  for iMetric = 1:numel(metricNames)
    ax = nexttile;
    hold(ax, 'on');
    syncBins = areaResult.syncBins;
    if ~isempty(syncBins) && isfield(syncBins, metricNames{iMetric})
      xVals = syncBins.meanRho;
      yVals = syncBins.(metricNames{iMetric});
      keep = isfinite(xVals) & isfinite(yVals);
      if any(keep)
        plot(ax, xVals(keep), yVals(keep), 'o-', 'Color', typeColor, ...
          'MarkerFaceColor', typeColor, 'LineWidth', 1.6, 'MarkerSize', 5);
      end
    end
    apply_manuscript_axes_style(ax, plotConfig, '<\rho>', metricLabels{iMetric}, ...
      sprintf('%s | %s | %s', sessionResult.sessionType, sessionResult.sessionName, areaName));
    apply_session_metric_ylim(ax, syncBins, metricNames{iMetric});
  end

  if opts.saveResults
    figBase = prepend_manuscript_plot_file_tag( ...
      sprintf('session_metrics_vs_sync_%s', areaKey), plotConfig);
    figFile = fullfile(outDir, [figBase, '.png']);
    exportgraphics(fig, figFile, 'Resolution', 150);
    figureFiles{end + 1} = figFile; %#ok<AGROW>
    fprintf('Saved %s\n', figFile);
  end

  if opts.plotSynchronyHistogram
    histFig = figure('Color', 'w', 'Name', sprintf('Session synchrony %s', areaName));
    ax = axes(histFig); %#ok<LAXES>
    rhoVals = areaResult.rho(isfinite(areaResult.rho));
    if ~isempty(rhoVals)
      histogram(ax, rhoVals, opts.nSyncBins, 'FaceColor', typeColor, 'EdgeColor', 'none');
    end
    apply_manuscript_axes_style(ax, plotConfig, '<\rho>', 'Window count', ...
      sprintf('%s | %s', sessionResult.sessionName, areaName));
    if opts.saveResults
      histBase = prepend_manuscript_plot_file_tag( ...
        sprintf('session_sync_hist_%s', areaKey), plotConfig);
      histFile = fullfile(outDir, [histBase, '.png']);
      exportgraphics(histFig, histFile, 'Resolution', 150);
      figureFiles{end + 1} = histFile; %#ok<AGROW>
      fprintf('Saved %s\n', histFile);
    end
  end
end
end

function apply_session_metric_ylim(ax, syncBins, metricName)
% APPLY_SESSION_METRIC_YLIM - Keep one failed fit from flattening the axis
if isempty(syncBins) || ~isfield(syncBins, metricName)
  return;
end
yVals = syncBins.(metricName)(:);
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

function fileTag = session_av_dallaporta_file_tag(sessionResult, opts)
% SESSION_AV_DALLAPORTA_FILE_TAG - Filename stem for one session
fileTag = sprintf('session_av_%s_%s_dallaporta_%s', ...
  matlab.lang.makeValidName(char(sessionResult.sessionType)), ...
  matlab.lang.makeValidName(char(sessionResult.sessionName)), ...
  matlab.lang.makeValidName(char(opts.powerLawFitMethod)));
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
sessionResult.figureFiles = {};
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
