%%
% Criticality d2 vs Bout Label Distributions
%
% READ FIRST:
%   src/criticality_manuscript/criticality_d2_bout_distributions_CONTEXT.md
%   That file is the handoff for later edits. It records the label key,
%   probe rules, tiling / non-overlap search, d2 settings, output paths,
%   and which distribution types are still unimplemented. A new Cursor
%   session will not have the chat that created this pipeline.
%
% For one subject, find windows whose bout-label distributions match each
% probe type, compute d2 on those windows, and compare interval_timing_task
% vs spontaneous.
%
% Variables:
%   subjectName     - Subject in spontaneous_session_list and interval_session_list
%   windowSize      - Behavior / d2 window length (s). Default 30.
%   tileStep        - Offset between non-overlapping tiling sweeps (s). Default 1.
%   minLabelCoverage - Minimum labeled fraction of a window. Default 0.95.
%   groomMinFrac    - Type 1: labels 2+4 occupancy must exceed this. Default 0.70.
%                     Label 2 = face/head/paw groom, label 4 = body groom.
%                     Label 3 is itch and is not part of type 1.
%   inactiveMinFrac - Type 2: label 1 occupancy must exceed this. Default 0.70.
%   entropyMin      - Type 3: Shannon entropy (bits) must exceed this.
%   clusterJsCutoff - Types 4-5: hierarchical JS merge cutoff (bits).
%   matchJsCutoff   - Types 4-5: max JS divergence for a spontaneous match.
%   d2Method, klFitMethod, klErrBars, binSizeD2, brainArea, pca / subsampling
%                   - Same d2 settings as criticality_spontaneous_vs_task.m
%   restrictToAwake - Spontaneous windows must lie in awake epochs when lfp.mat exists
%
% Bout ids: use bout_label_id_map, not first-appearance ids from the loaders.
%   1 inactive, 2 face/head/paw groom, 3 itch, 4 body groom, 5 locomotion,
%   6 rear, 7 right turn, 8 left turn, 9 eating
%
% Goal:
%   Compare d2 between spontaneous and interval windows that share a bout
%   distribution type. Types 1-3 search each context independently. Types 4-5
%   take the two most common interval occupancy clusters, then match
%   spontaneous windows. Within one type and context, kept windows are
%   non-overlapping. Additional distribution types can be added later as
%   extra probes; see the CONTEXT file before changing search rules.

%% Configuration
subjectName = 'ey9387';
windowSize = 30;          % seconds; also the d2 window length
tileStep = 1;             % seconds between tiling sweeps
minLabelCoverage = 0.95;
groomMinFrac = 0.70;      % labels 2 and 4 (face/head/paw groom, body groom)
inactiveMinFrac = 0.70;   % label 1 (inactive)
entropyMin = 2.0;         % bits; user-set high-entropy threshold
clusterJsCutoff = 0.20;   % bits; user-set interval clustering cutoff
matchJsCutoff = 0.15;     % bits; user-set spontaneous match cutoff

collectStart = 0;
collectEnd = [];          % [] = full session
brainArea = 'M23M56';
brainAreaCombinations = [];  % filled after paths
restrictToAwake = true;

d2Method = 'kl';          % 'euclidean' or 'kl'
klFitMethod = 'MaxLikelihood';
klErrBars = false;
runParallel = true;
nWorkers = 5;
klParallel = runParallel;
binSizeD2 = 0.04;
enablePermutations = false;
pcaFlag = false;
pcaFirstFlag = true;
nDim = 10;
useSubsampling = false;
nSubsamples = 40;
nNeuronsSubsample = 75;
minNeuronsMultiple = 1.1;
useLog10D2 = false;
nMinNeurons = 30;
minFiringRate = 0.1;
maxFiringRate = 150;
firingRateCheckTime = [];

plotResults = true;
saveResults = true;

if isempty(subjectName)
  error('Set subjectName to a subject in spontaneous_session_list / interval_session_list.');
end

setup_criticality_manuscript_paths('criticality_d2_bout_distributions');
paths = get_paths();
if isempty(brainAreaCombinations)
  brainAreaCombinations = default_manuscript_brain_area_combinations();
end

[d2Method, klFitMethod, klErrBars, klParallel] = normalize_kl_d2_options( ...
  d2Method, klFitMethod, klErrBars, klParallel);
if ~strcmp(d2Method, 'kl')
  runParallel = false;
  klParallel = false;
end
maybe_start_kl_d2_parallel_pool(d2Method, klErrBars, klParallel, nWorkers);

[~, labelNames, idKey] = bout_label_id_map();
nLabel = numel(idKey.ids);

fprintf('\n=== d2 vs Bout Label Distributions ===\n');
fprintf('Subject: %s\n', char(subjectName));
fprintf('Window: %.1f s; tile step: %.1f s; min coverage: %.2f\n', ...
  windowSize, tileStep, minLabelCoverage);
fprintf('Type 1 groom labels 2+4 > %.2f; type 2 inactive > %.2f; type 3 entropy > %.2f bits\n', ...
  groomMinFrac, inactiveMinFrac, entropyMin);
fprintf('Types 4-5 cluster JS cutoff %.3f; match JS cutoff %.3f\n', ...
  clusterJsCutoff, matchJsCutoff);
fprintf('d2Method: %s; brainArea: %s; restrictToAwake: %d\n', ...
  d2Method, char(brainArea), restrictToAwake);

%% Load candidate windows
intervalSessions = subject_session_table('interval', subjectName);
spontSessions = subject_session_table('spontaneous', subjectName);
if isempty(intervalSessions)
  error('No interval sessions for subject "%s".', subjectName);
end
if isempty(spontSessions)
  error('No spontaneous sessions for subject "%s".', subjectName);
end
fprintf('Sessions: %d interval, %d spontaneous\n', ...
  height(intervalSessions), height(spontSessions));

loadOpts = neuro_behavior_options();
loadOpts.collectStart = collectStart;
loadOpts.collectEnd = collectEnd;
loadOpts.loadBehaviorLabels = true;
loadOpts.useSpikeTimes = true;
loadOpts.minFiringRate = minFiringRate;
loadOpts.maxFiringRate = maxFiringRate;
loadOpts.firingRateCheckTime = firingRateCheckTime;

intervalPool = collect_context_windows(intervalSessions, 'interval', loadOpts, ...
  windowSize, tileStep, minLabelCoverage, restrictToAwake, brainArea, ...
  brainAreaCombinations, nLabel);
spontPool = collect_context_windows(spontSessions, 'spontaneous', loadOpts, ...
  windowSize, tileStep, minLabelCoverage, restrictToAwake, brainArea, ...
  brainAreaCombinations, nLabel);

fprintf('Candidate windows after coverage/awake filters: interval %d, spontaneous %d\n', ...
  intervalPool.nWin, spontPool.nWin);

%% Types 1-3: independent search
probeResults = struct([]);
probeResults = append_probe(probeResults, search_threshold_probe( ...
  'groom', 1, intervalPool, spontPool, ...
  intervalPool.occupancy(:, 2) + intervalPool.occupancy(:, 4), ...
  spontPool.occupancy(:, 2) + spontPool.occupancy(:, 4), groomMinFrac));
probeResults = append_probe(probeResults, search_threshold_probe( ...
  'inactive', 2, intervalPool, spontPool, ...
  intervalPool.occupancy(:, 1), spontPool.occupancy(:, 1), inactiveMinFrac));
probeResults = append_probe(probeResults, search_threshold_probe( ...
  'highEntropy', 3, intervalPool, spontPool, ...
  intervalPool.entropy, spontPool.entropy, entropyMin));

%% Types 4-5: most common interval distributions, then spontaneous matches
[clusterIds, prototypes, clusterSizes] = cluster_bout_occupancy_windows( ...
  intervalPool.occupancy, clusterJsCutoff);
[sortedSizes, sizeOrder] = sort(clusterSizes, 'descend');
fprintf('Interval occupancy clusters: %d (cutoff %.3f bits)\n', ...
  numel(clusterSizes), clusterJsCutoff);
for iCluster = 1:min(5, numel(sizeOrder))
  fprintf('  cluster %d: %d windows\n', sizeOrder(iCluster), sortedSizes(iCluster));
end

nCommon = min(2, numel(sizeOrder));
if nCommon < 2
  warning('criticality_d2_bout_distributions:FewClusters', ...
    'Fewer than two interval occupancy clusters; missing type 4/5 probes will be skipped.');
end
for iCommon = 1:nCommon
  probeId = 3 + iCommon;
  probeName = sprintf('common%d', iCommon);
  clusterIdx = sizeOrder(iCommon);
  probeResults = append_probe(probeResults, search_matched_probe( ...
    probeName, probeId, intervalPool, spontPool, clusterIds, clusterIdx, ...
    prototypes(clusterIdx, :), matchJsCutoff));
end

%% d2 on kept windows
d2Config = build_d2_config(windowSize, binSizeD2, d2Method, klFitMethod, ...
  klErrBars, klParallel, enablePermutations, pcaFlag, pcaFirstFlag, nDim, ...
  useSubsampling, nSubsamples, nNeuronsSubsample, minNeuronsMultiple, ...
  useLog10D2, nMinNeurons, restrictToAwake, brainArea);

probeResults = assign_d2_to_probes(probeResults, loadOpts, d2Config, ...
  brainArea, brainAreaCombinations);

%% Compare, plot, save
plotConfig = fill_manuscript_plot_config();
fileTag = sprintf('bout_d2_%s_w%.0f_d2%s', ...
  matlab.lang.makeValidName(char(subjectName)), windowSize, ...
  matlab.lang.makeValidName(char(d2Method)));
if strcmp(d2Method, 'kl')
  fileTag = sprintf('%s_%s', fileTag, matlab.lang.makeValidName(char(klFitMethod)));
end
saveDir = fullfile(paths.dropPath, 'criticality_manuscript');
if saveResults && ~isfolder(saveDir)
  mkdir(saveDir);
end

summaryTable = table();
for iProbe = 1:numel(probeResults)
  probeResults(iProbe).summary = summarize_probe_d2(probeResults(iProbe), useLog10D2);
  print_probe_summary(probeResults(iProbe));
  summaryTable = [summaryTable; probeResults(iProbe).summary]; %#ok<AGROW>
  if plotResults
    fig = plot_probe_comparison(probeResults(iProbe), labelNames, plotConfig, useLog10D2);
    if saveResults
      figFile = fullfile(saveDir, sprintf('%s_%s.png', fileTag, probeResults(iProbe).name));
      saveas(fig, figFile);
      fprintf('Saved %s\n', figFile);
    end
  end
end

if saveResults
  outFile = fullfile(saveDir, [fileTag, '.mat']);
  analysisConfig = struct( ...
    'subjectName', subjectName, ...
    'windowSize', windowSize, ...
    'tileStep', tileStep, ...
    'minLabelCoverage', minLabelCoverage, ...
    'groomMinFrac', groomMinFrac, ...
    'inactiveMinFrac', inactiveMinFrac, ...
    'entropyMin', entropyMin, ...
    'clusterJsCutoff', clusterJsCutoff, ...
    'matchJsCutoff', matchJsCutoff, ...
    'd2Method', d2Method, ...
    'klFitMethod', klFitMethod, ...
    'brainArea', brainArea, ...
    'restrictToAwake', restrictToAwake, ...
    'collectStart', collectStart, ...
    'collectEnd', collectEnd, ...
    'labelNames', {labelNames});
  save(outFile, 'probeResults', 'summaryTable', 'analysisConfig', ...
    'intervalPool', 'spontPool', 'clusterIds', 'prototypes', 'clusterSizes');
  fprintf('Saved %s\n', outFile);
end

fprintf('\nDone.\n');

%% Local functions
function sessionTable = subject_session_table(sessionType, subjectName)
% SUBJECT_SESSION_TABLE - Manuscript sessions for one subject and type

entries = manuscript_sessions_for_type(sessionType);
sessionTable = struct2table(entries);
sessionTable = filter_manuscript_session_table_by_subject(sessionTable, subjectName);
end

function pool = collect_context_windows(sessionTable, sessionType, loadOpts, ...
    windowSize, tileStep, minLabelCoverage, restrictToAwake, brainArea, ...
    brainAreaCombinations, nLabel)
% COLLECT_CONTEXT_WINDOWS - Multi-sweep occupancy windows for one context

pool = empty_window_pool(nLabel);
nSession = height(sessionTable);
for iSession = 1:nSession
  sessionName = sessionTable.sessionName{iSession};
  subjectName = sessionTable.subjectName{iSession};
  fprintf('\n-- %s / %s / %s --\n', sessionType, subjectName, sessionName);
  try
    dataStruct = load_bout_session(sessionType, sessionName, subjectName, ...
      loadOpts, brainArea, brainAreaCombinations);
  catch ME
    warning('criticality_d2_bout_distributions:LoadFailed', ...
      'Skipping %s / %s: %s', sessionType, sessionName, ME.message);
    continue;
  end
  if ~isfield(dataStruct, 'dataBhv') || isempty(dataStruct.dataBhv)
    warning('criticality_d2_bout_distributions:NoBouts', ...
      'Skipping %s / %s: no bout table.', sessionType, sessionName);
    continue;
  end

  [rangeStart, rangeEnd] = session_collect_range(dataStruct, loadOpts);
  if ~(rangeEnd > rangeStart + windowSize)
    warning('criticality_d2_bout_distributions:ShortSession', ...
      'Skipping %s / %s: collect range %.1f-%.1f s is shorter than windowSize.', ...
      sessionType, sessionName, rangeStart, rangeEnd);
    continue;
  end

  [winStart, winEnd, winCenter, sweepOffset] = tile_nonoverlapping_windows( ...
    rangeStart, rangeEnd, windowSize, tileStep);
  [occupancy, coverage, entropy] = window_bout_occupancy( ...
    dataStruct.dataBhv, winStart, winEnd);
  keepWin = coverage >= minLabelCoverage;
  if strcmpi(sessionType, 'spontaneous') && restrictToAwake
    keepWin = keepWin & windows_in_awake_segments(dataStruct, winStart, winEnd, ...
      [rangeStart, rangeEnd], restrictToAwake);
  end
  nKeep = nnz(keepWin);
  fprintf('  tiled %d windows; kept %d after coverage/awake filters\n', ...
    numel(winStart), nKeep);
  if nKeep < 1
    continue;
  end

  pool = append_window_pool(pool, sessionType, subjectName, sessionName, ...
    iSession, winStart(keepWin), winEnd(keepWin), winCenter(keepWin), ...
    sweepOffset(keepWin), occupancy(keepWin, :), coverage(keepWin), entropy(keepWin));
end
end

function dataStruct = load_bout_session(sessionType, sessionName, subjectName, ...
    loadOpts, brainArea, brainAreaCombinations)
% LOAD_BOUT_SESSION - Spikes + bouts, then manuscript brain-area selection

loadArgs = build_session_load_args(sessionType, sessionName, loadOpts, subjectName);
dataStruct = load_session_data(sessionType, 'spikes', loadArgs{:});
[dataStruct, areaOk] = apply_manuscript_brain_area_selection( ...
  dataStruct, brainArea, brainAreaCombinations);
if ~areaOk
  error('Brain area %s is not in this session.', char(brainArea));
end
end

function [rangeStart, rangeEnd] = session_collect_range(dataStruct, loadOpts)
% SESSION_COLLECT_RANGE - Loaded collect interval in seconds

rangeStart = 0;
if isfield(loadOpts, 'collectStart') && ~isempty(loadOpts.collectStart)
  rangeStart = loadOpts.collectStart;
end
rangeEnd = [];
if isfield(dataStruct, 'spikeData') && isfield(dataStruct.spikeData, 'collectStart') ...
    && ~isempty(dataStruct.spikeData.collectStart)
  rangeStart = dataStruct.spikeData.collectStart;
end
if isfield(dataStruct, 'spikeData') && isfield(dataStruct.spikeData, 'collectEnd') ...
    && ~isempty(dataStruct.spikeData.collectEnd)
  rangeEnd = dataStruct.spikeData.collectEnd;
elseif isfield(dataStruct, 'opts') && isfield(dataStruct.opts, 'collectEnd') ...
    && ~isempty(dataStruct.opts.collectEnd)
  rangeEnd = dataStruct.opts.collectEnd;
elseif isfield(dataStruct, 'spikeTimes') && ~isempty(dataStruct.spikeTimes)
  rangeEnd = max(dataStruct.spikeTimes);
elseif isfield(dataStruct, 'dataBhv') && ~isempty(dataStruct.dataBhv)
  rangeEnd = max(dataStruct.dataBhv.StartTime + dataStruct.dataBhv.Dur);
end
if isempty(rangeEnd) || ~isfinite(rangeEnd)
  error('Could not determine session collect end.');
end
end

function keepWin = windows_in_awake_segments(dataStruct, winStart, winEnd, ...
    timeRange, restrictToAwake)
% WINDOWS_IN_AWAKE_SEGMENTS - True when a window lies fully in one awake epoch

keepWin = true(numel(winStart), 1);
config = struct('restrictToAwake', restrictToAwake);
[segments, applyFilter] = resolve_spontaneous_awake_segments(dataStruct, config, timeRange);
if ~applyFilter
  return;
end
keepWin = false(numel(winStart), 1);
if isempty(segments)
  return;
end
for iSeg = 1:numel(segments)
  keepWin = keepWin | (winStart >= segments(iSeg).start & winEnd <= segments(iSeg).end);
end
end

function pool = empty_window_pool(nLabel)
% EMPTY_WINDOW_POOL - Empty candidate-window collection

pool = struct();
pool.nWin = 0;
pool.sessionType = {};
pool.subjectName = {};
pool.sessionName = {};
pool.sessionIdx = zeros(0, 1);
pool.winStart = zeros(0, 1);
pool.winEnd = zeros(0, 1);
pool.winCenter = zeros(0, 1);
pool.sweepOffset = zeros(0, 1);
pool.occupancy = zeros(0, nLabel);
pool.coverage = zeros(0, 1);
pool.entropy = zeros(0, 1);
end

function pool = append_window_pool(pool, sessionType, subjectName, sessionName, ...
    sessionIdx, winStart, winEnd, winCenter, sweepOffset, occupancy, coverage, entropy)
% APPEND_WINDOW_POOL - Add one session's kept candidate windows

nAdd = numel(winStart);
pool.sessionType = [pool.sessionType; repmat({sessionType}, nAdd, 1)];
pool.subjectName = [pool.subjectName; repmat({subjectName}, nAdd, 1)];
pool.sessionName = [pool.sessionName; repmat({sessionName}, nAdd, 1)];
pool.sessionIdx = [pool.sessionIdx; repmat(sessionIdx, nAdd, 1)];
pool.winStart = [pool.winStart; winStart(:)];
pool.winEnd = [pool.winEnd; winEnd(:)];
pool.winCenter = [pool.winCenter; winCenter(:)];
pool.sweepOffset = [pool.sweepOffset; sweepOffset(:)];
pool.occupancy = [pool.occupancy; occupancy];
pool.coverage = [pool.coverage; coverage(:)];
pool.entropy = [pool.entropy; entropy(:)];
pool.nWin = numel(pool.winStart);
end

function probe = search_threshold_probe(probeName, probeId, intervalPool, spontPool, ...
    intervalScore, spontScore, minScore)
% SEARCH_THRESHOLD_PROBE - Types 1-3: independent greedy search per context

intervalKeep = intervalScore > minScore;
spontKeep = spontScore > minScore;
intervalSel = select_nonoverlapping_windows(intervalPool.sessionIdx(intervalKeep), ...
  intervalPool.winStart(intervalKeep), intervalPool.winEnd(intervalKeep), ...
  intervalScore(intervalKeep), true);
spontSel = select_nonoverlapping_windows(spontPool.sessionIdx(spontKeep), ...
  spontPool.winStart(spontKeep), spontPool.winEnd(spontKeep), ...
  spontScore(spontKeep), true);

intervalIdx = find(intervalKeep);
spontIdx = find(spontKeep);
intervalIdx = intervalIdx(intervalSel);
spontIdx = spontIdx(spontSel);

probe = pack_probe(probeName, probeId, intervalPool, intervalIdx, intervalScore(intervalIdx), ...
  nan(numel(intervalIdx), 1), spontPool, spontIdx, spontScore(spontIdx), ...
  nan(numel(spontIdx), 1), []);
fprintf('Type %d %s: interval %d windows, spontaneous %d windows\n', ...
  probeId, probeName, numel(intervalIdx), numel(spontIdx));
end

function probe = search_matched_probe(probeName, probeId, intervalPool, spontPool, ...
    clusterIds, clusterIdx, prototype, matchJsCutoff)
% SEARCH_MATCHED_PROBE - Types 4-5: keep cluster members, then match spontaneous

memberMask = clusterIds == clusterIdx;
memberIdx = find(memberMask);
jsToMedoid = jensen_shannon_divergence(intervalPool.occupancy(memberIdx, :), prototype);
intervalSel = select_nonoverlapping_windows(intervalPool.sessionIdx(memberIdx), ...
  intervalPool.winStart(memberIdx), intervalPool.winEnd(memberIdx), ...
  jsToMedoid, false);
intervalIdx = memberIdx(intervalSel);
intervalScore = jsToMedoid(intervalSel);

[matchIdx, matchJs] = match_nearest_bout_windows( ...
  intervalPool.occupancy(intervalIdx, :), intervalPool.sessionIdx(intervalIdx), ...
  intervalPool.winStart(intervalIdx), intervalPool.winEnd(intervalIdx), ...
  spontPool.occupancy, spontPool.sessionIdx, spontPool.winStart, spontPool.winEnd, ...
  matchJsCutoff);

pairedInterval = matchIdx > 0;
spontIdx = matchIdx(pairedInterval);
spontScore = matchJs(pairedInterval);
intervalJs = nan(numel(intervalIdx), 1);
intervalJs(pairedInterval) = matchJs(pairedInterval);

probe = pack_probe(probeName, probeId, intervalPool, intervalIdx, intervalScore, ...
  intervalJs, spontPool, spontIdx, spontScore, matchJs(pairedInterval), ...
  prototype);
fprintf('Type %d %s: interval %d windows, spontaneous matches %d\n', ...
  probeId, probeName, numel(intervalIdx), numel(spontIdx));
end

function probe = pack_probe(probeName, probeId, intervalPool, intervalIdx, intervalScore, ...
    intervalJs, spontPool, spontIdx, spontScore, spontJs, prototype)
% PACK_PROBE - Window tables for one distribution type

probe = struct();
probe.name = probeName;
probe.id = probeId;
probe.prototype = prototype;
probe.interval = pool_subset_table(intervalPool, intervalIdx, intervalScore, intervalJs);
probe.spontaneous = pool_subset_table(spontPool, spontIdx, spontScore, spontJs);
probe.summary = table();
end

function winTable = pool_subset_table(pool, idx, score, jsVal)
% POOL_SUBSET_TABLE - Kept windows from one candidate pool

nWin = numel(idx);
winTable = table();
if nWin < 1
  winTable.sessionType = {};
  winTable.subjectName = {};
  winTable.sessionName = {};
  winTable.sessionIdx = zeros(0, 1);
  winTable.winStart = zeros(0, 1);
  winTable.winEnd = zeros(0, 1);
  winTable.winCenter = zeros(0, 1);
  winTable.sweepOffset = zeros(0, 1);
  winTable.coverage = zeros(0, 1);
  winTable.entropy = zeros(0, 1);
  winTable.score = zeros(0, 1);
  winTable.jsDiv = zeros(0, 1);
  winTable.d2 = zeros(0, 1);
  winTable.occupancy = zeros(0, size(pool.occupancy, 2));
  return;
end

winTable.sessionType = pool.sessionType(idx);
winTable.subjectName = pool.subjectName(idx);
winTable.sessionName = pool.sessionName(idx);
winTable.sessionIdx = pool.sessionIdx(idx);
winTable.winStart = pool.winStart(idx);
winTable.winEnd = pool.winEnd(idx);
winTable.winCenter = pool.winCenter(idx);
winTable.sweepOffset = pool.sweepOffset(idx);
winTable.coverage = pool.coverage(idx);
winTable.entropy = pool.entropy(idx);
winTable.score = score(:);
winTable.jsDiv = jsVal(:);
winTable.d2 = nan(nWin, 1);
winTable.occupancy = pool.occupancy(idx, :);
end

function probeResults = append_probe(probeResults, probe)
% APPEND_PROBE - Add one probe struct to the result array

if isempty(probeResults)
  probeResults = probe;
else
  probeResults(end + 1) = probe;
end
end

function d2Config = build_d2_config(windowSize, binSizeD2, d2Method, klFitMethod, ...
    klErrBars, klParallel, enablePermutations, pcaFlag, pcaFirstFlag, nDim, ...
    useSubsampling, nSubsamples, nNeuronsSubsample, minNeuronsMultiple, ...
    useLog10D2, nMinNeurons, restrictToAwake, brainArea)
% BUILD_D2_CONFIG - AR/d2 settings for explicit window centers

d2Config = struct();
d2Config.slidingWindowSize = windowSize;
d2Config.stepSize = windowSize;
d2Config.binSize = binSizeD2;
d2Config.useOptimalBinWindowFunction = false;
d2Config.analyzeD2 = true;
d2Config.analyzeMrBr = false;
d2Config.pcaFlag = double(pcaFlag);
d2Config.pcaFirstFlag = double(pcaFirstFlag);
d2Config.nDim = nDim;
d2Config.enablePermutations = enablePermutations;
d2Config.nShuffles = 0;
d2Config.normalizeD2 = false;
d2Config.useLog10D2 = useLog10D2;
d2Config.makePlots = false;
d2Config.saveData = false;
d2Config.pOrder = 10;
d2Config.critType = 2;
d2Config.d2Method = d2Method;
d2Config.klFitMethod = klFitMethod;
d2Config.klErrBars = klErrBars;
d2Config.klParallel = klParallel;
d2Config.minSpikesPerBin = 2.5;
d2Config.minBinsPerWindow = 1000;
d2Config.maxSpikesPerBin = 100;
d2Config.nMinNeurons = nMinNeurons;
d2Config.useSubsampling = useSubsampling;
d2Config.nSubsamples = nSubsamples;
d2Config.nNeuronsSubsample = nNeuronsSubsample;
d2Config.minNeuronsMultiple = minNeuronsMultiple;
d2Config.restrictToAwake = restrictToAwake;
if ~isempty(brainArea)
  d2Config.brainAreas = {brainArea};
end
end

function probeResults = assign_d2_to_probes(probeResults, loadOpts, d2Config, ...
    brainArea, brainAreaCombinations)
% ASSIGN_D2_TO_PROBES - Compute d2 once per session for all kept windows

sessionJobs = collect_d2_session_jobs(probeResults);
nJob = numel(sessionJobs);
for iJob = 1:nJob
  job = sessionJobs(iJob);
  fprintf('\n-- d2 %s / %s (%d windows) --\n', job.sessionType, job.sessionName, ...
    numel(job.winCenter));
  try
    dataStruct = load_bout_session(job.sessionType, job.sessionName, job.subjectName, ...
      loadOpts, brainArea, brainAreaCombinations);
    sessionConfig = d2Config;
    sessionConfig.windowCenterTimes = unique(job.winCenter(:)', 'sorted');
    arResults = criticality_ar_analysis(dataStruct, sessionConfig);
    [d2Vals, d2Centers] = extract_area_d2(arResults, brainArea);
  catch ME
    warning('criticality_d2_bout_distributions:D2Failed', ...
      'd2 failed for %s / %s: %s', job.sessionType, job.sessionName, ME.message);
    continue;
  end
  probeResults = write_session_d2(probeResults, job.sessionType, job.sessionName, ...
    d2Centers, d2Vals);
end
end

function sessionJobs = collect_d2_session_jobs(probeResults)
% COLLECT_D2_SESSION_JOBS - Unique sessions and window centers across probes

sessionJobs = struct('sessionType', {}, 'subjectName', {}, 'sessionName', {}, ...
  'winCenter', {});
for iProbe = 1:numel(probeResults)
  sessionJobs = add_table_jobs(sessionJobs, probeResults(iProbe).interval);
  sessionJobs = add_table_jobs(sessionJobs, probeResults(iProbe).spontaneous);
end
end

function sessionJobs = add_table_jobs(sessionJobs, winTable)
% ADD_TABLE_JOBS - Merge one window table into the d2 job list

if isempty(winTable) || height(winTable) < 1
  return;
end
for iWin = 1:height(winTable)
  jobIdx = find_session_job(sessionJobs, winTable.sessionType{iWin}, winTable.sessionName{iWin});
  if isempty(jobIdx)
    sessionJobs(end + 1).sessionType = winTable.sessionType{iWin}; %#ok<AGROW>
    sessionJobs(end).subjectName = winTable.subjectName{iWin};
    sessionJobs(end).sessionName = winTable.sessionName{iWin};
    sessionJobs(end).winCenter = winTable.winCenter(iWin);
  else
    sessionJobs(jobIdx).winCenter(end + 1, 1) = winTable.winCenter(iWin);
  end
end
end

function jobIdx = find_session_job(sessionJobs, sessionType, sessionName)
% FIND_SESSION_JOB - Index of an existing d2 job, or []

jobIdx = [];
for iJob = 1:numel(sessionJobs)
  if strcmp(sessionJobs(iJob).sessionType, sessionType) ...
      && strcmp(sessionJobs(iJob).sessionName, sessionName)
    jobIdx = iJob;
    return;
  end
end
end

function [d2Vals, d2Centers] = extract_area_d2(arResults, brainArea)
% EXTRACT_AREA_D2 - d2 and centers for the requested brain area

d2Vals = [];
d2Centers = [];
if isempty(arResults) || ~isfield(arResults, 'areas')
  return;
end
areaIdx = find(strcmp(arResults.areas, brainArea), 1);
if isempty(areaIdx) && isfield(arResults, 'params') && isfield(arResults.params, 'areasToTest') ...
    && ~isempty(arResults.params.areasToTest)
  areaIdx = arResults.params.areasToTest(1);
end
if isempty(areaIdx)
  return;
end
d2Vals = arResults.d2{areaIdx}(:);
d2Centers = arResults.startS{areaIdx}(:);
end

function probeResults = write_session_d2(probeResults, sessionType, sessionName, ...
    d2Centers, d2Vals)
% WRITE_SESSION_D2 - Copy session d2 values onto matching probe windows

for iProbe = 1:numel(probeResults)
  if strcmpi(sessionType, 'interval')
    probeResults(iProbe).interval = assign_table_d2( ...
      probeResults(iProbe).interval, sessionName, d2Centers, d2Vals);
  else
    probeResults(iProbe).spontaneous = assign_table_d2( ...
      probeResults(iProbe).spontaneous, sessionName, d2Centers, d2Vals);
  end
end
end

function winTable = assign_table_d2(winTable, sessionName, d2Centers, d2Vals)
% ASSIGN_TABLE_D2 - Match window centers to AR startS values

if isempty(winTable) || height(winTable) < 1 || isempty(d2Centers)
  return;
end
inSession = strcmp(winTable.sessionName, sessionName);
hitIdx = find(inSession);
for iHit = 1:numel(hitIdx)
  rowIdx = hitIdx(iHit);
  [minDiff, nearIdx] = min(abs(d2Centers - winTable.winCenter(rowIdx)));
  if minDiff <= 1e-3
    winTable.d2(rowIdx) = d2Vals(nearIdx);
  end
end
end

function summaryRow = summarize_probe_d2(probe, useLog10D2)
% SUMMARIZE_PROBE_D2 - n / mean / median / SEM and rank-sum p-value

intervalD2 = finite_d2(probe.interval, useLog10D2);
spontD2 = finite_d2(probe.spontaneous, useLog10D2);
pRanksum = nan;
if numel(intervalD2) >= 2 && numel(spontD2) >= 2
  pRanksum = ranksum(intervalD2, spontD2);
end

summaryRow = table();
summaryRow.probeName = {probe.name};
summaryRow.probeId = probe.id;
summaryRow.nInterval = numel(intervalD2);
summaryRow.nSpontaneous = numel(spontD2);
summaryRow.meanInterval = mean_or_nan(intervalD2);
summaryRow.meanSpontaneous = mean_or_nan(spontD2);
summaryRow.medianInterval = median_or_nan(intervalD2);
summaryRow.medianSpontaneous = median_or_nan(spontD2);
summaryRow.semInterval = sem_or_nan(intervalD2);
summaryRow.semSpontaneous = sem_or_nan(spontD2);
summaryRow.pRanksum = pRanksum;
end

function d2Vals = finite_d2(winTable, useLog10D2)
% FINITE_D2 - Finite window d2 values, optionally log10

d2Vals = [];
if isempty(winTable) || height(winTable) < 1
  return;
end
d2Vals = winTable.d2(:);
d2Vals = d2Vals(isfinite(d2Vals));
if useLog10D2
  d2Vals = d2Vals(d2Vals > 0);
  d2Vals = log10(d2Vals);
end
end

function val = mean_or_nan(x)
if isempty(x)
  val = nan;
else
  val = mean(x);
end
end

function val = median_or_nan(x)
if isempty(x)
  val = nan;
else
  val = median(x);
end
end

function val = sem_or_nan(x)
if numel(x) < 2
  val = nan;
else
  val = std(x) / sqrt(numel(x));
end
end

function print_probe_summary(probe)
% PRINT_PROBE_SUMMARY - Console summary for one probe

s = probe.summary;
fprintf(['%s (type %d): spontaneous n=%d mean=%.4g median=%.4g; ', ...
  'interval n=%d mean=%.4g median=%.4g; ranksum p=%.4g\n'], ...
  s.probeName{1}, s.probeId, s.nSpontaneous, s.meanSpontaneous, s.medianSpontaneous, ...
  s.nInterval, s.meanInterval, s.medianInterval, s.pRanksum);
end

function fig = plot_probe_comparison(probe, labelNames, plotConfig, useLog10D2)
% PLOT_PROBE_COMPARISON - d2 strip/box and mean occupancy for one probe

fig = figure('Color', 'w', 'Name', sprintf('d2 bout %s', probe.name));
tiled = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

axD2 = nexttile(tiled);
hold(axD2, 'on');
spontD2 = finite_d2(probe.spontaneous, useLog10D2);
intervalD2 = finite_d2(probe.interval, useLog10D2);
plot_context_strip(axD2, 1, spontD2, colors_for_tasks('spontaneous'));
plot_context_strip(axD2, 2, intervalD2, colors_for_tasks('interval'));
xlim(axD2, [0.5, 2.5]);
set(axD2, 'XTick', [1, 2], 'XTickLabel', {'spontaneous', 'interval'});
yLabel = 'd2';
if useLog10D2
  yLabel = 'log10(d2)';
end
apply_manuscript_axes_style(axD2, plotConfig, '', yLabel, ...
  sprintf('%s d2', probe.name));

axOcc = nexttile(tiled);
hold(axOcc, 'on');
spontOcc = mean_occupancy(probe.spontaneous);
intervalOcc = mean_occupancy(probe.interval);
barData = [spontOcc; intervalOcc];
barHandle = bar(axOcc, barData', 'grouped');
if numel(barHandle) >= 1
  barHandle(1).FaceColor = colors_for_tasks('spontaneous');
end
if numel(barHandle) >= 2
  barHandle(2).FaceColor = colors_for_tasks('interval');
end
set(axOcc, 'XTick', 1:numel(labelNames), 'XTickLabel', labelNames);
xtickangle(axOcc, 45);
apply_manuscript_axes_style(axOcc, plotConfig, '', 'mean occupancy', ...
  sprintf('%s occupancy', probe.name));
legend(axOcc, {'spontaneous', 'interval'}, 'Location', 'best', 'Box', 'off');
end

function plot_context_strip(ax, xPos, d2Vals, faceColor)
% PLOT_CONTEXT_STRIP - Box plus jittered window d2 values

if isempty(d2Vals)
  return;
end
boxchart(ax, repmat(xPos, numel(d2Vals), 1), d2Vals, ...
  'BoxFaceColor', faceColor, 'MarkerStyle', 'none', 'BoxFaceAlpha', 0.25);
jitter = (rand(numel(d2Vals), 1) - 0.5) * 0.18;
scatter(ax, xPos + jitter, d2Vals, 28, faceColor, 'filled', ...
  'MarkerFaceAlpha', 0.7, 'MarkerEdgeColor', 'none');
end

function meanOcc = mean_occupancy(winTable)
% MEAN_OCCUPANCY - Mean occupancy row, or zeros if no windows

nLabel = 9;
if isempty(winTable) || height(winTable) < 1
  meanOcc = zeros(1, nLabel);
  return;
end
meanOcc = mean(winTable.occupancy, 1);
end
