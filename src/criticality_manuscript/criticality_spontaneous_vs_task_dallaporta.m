%%
% Criticality Spontaneous vs Task, Dalla Porta avalanche analysis
%
% Variables:
%   subjectName, taskTypes - Same subject/task selection as
%       criticality_spontaneous_vs_task.m
%   collectStart, collectEnd - Analysis range in seconds
%   avWindow - Nonoverlapping avalanche / synchrony window (s)
%   corrBinSize - Spike bin width for pairwise correlations (s)
%   nSyncBins - Number of synchrony bins spanning observed <rho>
%   brainArea, brainAreaCombinations, areasToPlot
%   powerLawFitMethod - 'plfit2023' (current pipeline) or 'dallaporta'
%       (paper MLE with fixed size/duration bounds)
%   sizeFitMin, sizeFitMax, durFitMin, durFitMax - Used when
%       powerLawFitMethod is 'dallaporta' (paper: 3/35 and 2/18)
%   plotResults, saveResults, useSessionCache, forceRecompute
%
% Goal:
%   Population wrapper around session_av_dallaporta.m. Loop the selected
%   sessions, call the single-session function with plotResults false,
%   then plot DCC / tau / alpha vs synchrony by session type.
%   Spontaneous sessions keep awake epochs only. Task sessions use the
%   full collect range (no engagement split). d2 / PRG are not run.

%% Configuration
subjectName = 'ey9166';
taskTypes = {'interval'};  % one or more of 'reach', 'interval', 'semicircle'
dataSource = 'spikes';
collectStart = [];
collectEnd = 180 * 60;
% collectEnd = [];  % [] = full session
avWindow = 10;              % nonoverlapping window (s); paper uses 5
corrBinSize = 0.04;        % pairwise-correlation bin width (s); paper uses 0.02
mexicanHatSigma1 = 0.100;  % Mexican-hat Gaussian SD (s)
mexicanHatSigma2 = 0.400;
nSyncBins = 30;
minSpikesPerWindow = 10;
nMinNeurons = 10;

% Paths first — needed by default_manuscript_brain_area_combinations
setup_criticality_manuscript_paths('criticality_spontaneous_vs_task_dallaporta');
paths = get_paths();
set_manuscript_av_window([]);

brainArea = 'M23M56';
% brainArea = 'M56';
% brainArea = 'VS';
brainAreaCombinations = default_manuscript_brain_area_combinations();
areasToPlot = {};

powerLawFitMethod = 'plfit2023';  % 'plfit2023' or 'dallaporta'
% powerLawFitMethod = 'dallaporta';
sizeFitMin = 3;
sizeFitMax = 35;
durFitMin = 2;
durFitMax = 18;
gofThreshold = 0.8;
compareTailModels = false;
avalancheDetectionMode = 'meanIsiZero';
plfit2023Path = '';
restrictToAwake = false;
useSessionCache = true;
forceRecompute = false;
plotResults = true;  % population figures; session_av_dallaporta is called with plotResults false
saveResults = true;
plotSynchronyHistogram = true;

taskTypes = normalize_dallaporta_task_types(taskTypes);
if isempty(subjectName)
  error('Set subjectName to a subject in spontaneous_session_list / the task session list.');
end
if ~(isscalar(avWindow) && isfinite(avWindow) && avWindow > 0)
  error('avWindow must be a positive scalar (seconds).');
end
if ~(isscalar(nSyncBins) && nSyncBins >= 1)
  error('nSyncBins must be a positive integer.');
end
nSyncBins = round(nSyncBins);
powerLawFitMethod = normalize_dallaporta_fit_method(powerLawFitMethod);
if strcmp(powerLawFitMethod, 'dallaporta')
  if ~(sizeFitMin < sizeFitMax && durFitMin < durFitMax)
    error('Dalla Porta fit bounds must satisfy sizeFitMin < sizeFitMax and durFitMin < durFitMax.');
  end
end

opts = struct();
opts.subjectName = subjectName;
opts.taskTypes = taskTypes;
opts.dataSource = dataSource;
opts.collectStart = collectStart;
opts.collectEnd = collectEnd;
opts.avWindow = avWindow;
opts.corrBinSize = corrBinSize;
opts.mexicanHatSigma1 = mexicanHatSigma1;
opts.mexicanHatSigma2 = mexicanHatSigma2;
opts.nSyncBins = nSyncBins;
opts.minSpikesPerWindow = minSpikesPerWindow;
opts.nMinNeurons = nMinNeurons;
opts.brainArea = brainArea;
opts.brainAreaCombinations = brainAreaCombinations;
opts.areasToPlot = areasToPlot;
opts.powerLawFitMethod = powerLawFitMethod;
opts.sizeFitMin = sizeFitMin;
opts.sizeFitMax = sizeFitMax;
opts.durFitMin = durFitMin;
opts.durFitMax = durFitMax;
opts.gofThreshold = gofThreshold;
opts.compareTailModels = compareTailModels;
opts.avalancheDetectionMode = avalancheDetectionMode;
opts.plfit2023Path = plfit2023Path;
opts.restrictToAwake = restrictToAwake;
opts.useSessionCache = useSessionCache;
opts.forceRecompute = forceRecompute;
opts.plotResults = plotResults;
opts.saveResults = saveResults;
opts.plotSynchronyHistogram = plotSynchronyHistogram;

if strcmpi(opts.powerLawFitMethod, 'plfit2023')
  [~, plfit2023Path] = resolve_power_law_paths('', opts.plfit2023Path);
  opts.plfit2023Path = plfit2023Path;
end

sessionTypes = order_manuscript_session_types([{'spontaneous'}, opts.taskTypes]);
sessionTable = build_dallaporta_session_table(sessionTypes);
sessionTable = filter_manuscript_session_table_by_subject(sessionTable, opts.subjectName);
if height(sessionTable) == 0
  error('criticality_spontaneous_vs_task_dallaporta:NoSessions', ...
    'No sessions for subject "%s".', char(opts.subjectName));
end

print_dallaporta_run_header(opts, sessionTypes, sessionTable);

sessionOpts = opts;
sessionOpts.plotResults = false;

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
    sessionResults(iSess) = session_av_dallaporta( ...
      sessionType, sessionName, subjectName, sessionOpts);
    sessionResults(iSess).success = true;
  catch ME
    sessionResults(iSess).success = false;
    sessionResults(iSess).errorMessage = ME.message;
    fprintf('  Session failed: %s\n', ME.message);
    continue;
  end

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

%% Local functions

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
if strcmp(opts.powerLawFitMethod, 'dallaporta')
  fprintf(['Power-law fit: dallaporta MLE; size [%.0f, %.0f], ', ...
    'duration [%.0f, %.0f]\n'], ...
    opts.sizeFitMin, opts.sizeFitMax, opts.durFitMin, opts.durFitMax);
else
  fprintf('Power-law fit: %s (estimated xmin/xmax)\n', opts.powerLawFitMethod);
end
fprintf('Brain area: %s\n', char(opts.brainArea));
fprintf('Spontaneous: awake epochs only. Tasks: full collect, no engagement split.\n');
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
  % close(fig);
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
    % close(histFig);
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
fileTag = sprintf('spont_vs_%s_%s_dallaporta_%s', taskTag, ...
  matlab.lang.makeValidName(char(opts.subjectName)), ...
  matlab.lang.makeValidName(char(opts.powerLawFitMethod)));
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
cacheParams.sizeFitMin = opts.sizeFitMin;
cacheParams.sizeFitMax = opts.sizeFitMax;
cacheParams.durFitMin = opts.durFitMin;
cacheParams.durFitMax = opts.durFitMax;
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
