function logTable = alignment_interval_task_events(logTable, sessionDir)
% ALIGNMENT_INTERVAL_TASK_EVENTS - Put interval-task timestamps on the ephys clock
%
% Variables:
%   logTable   - Table with timestampMs, event, and value from revised_interval_*.csv
%   sessionDir - Session folder that may contain alignment/alignment_parameters.txt
%
% Goal:
%   SYNC rows are the LED pulses written into alignment_parameters.txt.
%   The anchor burst in that file (first matched sync, or the 5-pulse burst)
%   is neural_burst_center_s, already seconds from the first neural-clock
%   sample. Task times keep their Arduino spacing from that burst:
%     ephys_s = neural_burst_center_s + (task_s - task_anchor_burst_s)
%   The file slope is camera seconds per ephys second. It is not applied:
%   the task clock emitted the pulses and is not the camera timestamp clock.
%   Spikes and bouts already use this ephys clock. Sessions with no alignment
%   file are returned unchanged, so outcome times stay session-relative.
%   Differences of timestampMs (poke duration) are not rescaled.
%
% Returns:
%   logTable - Same rows, plus timestampEphysS when an alignment file exists

if nargin < 2 || isempty(sessionDir) || isempty(logTable)
  return;
end

dataPrepDir = fullfile(fileparts(mfilename('fullpath')), '..', 'data_prep');
if isfolder(dataPrepDir)
  addpath(dataPrepDir);
end

alignParams = read_alignment_parameters(sessionDir);
if isempty(alignParams)
  return;
end

taskAnchorS = task_sync_anchor_s(logTable, alignParams);
taskS = logTable.timestampMs / 1000;
logTable.timestampEphysS = alignParams.neuralBurstCenterS + (taskS - taskAnchorS);

fprintf('Interval task clock: SYNC burst %.3f s -> ephys %.3f s (%s)\n', ...
  taskAnchorS, alignParams.neuralBurstCenterS, alignParams.procedure);
end

function taskAnchorS = task_sync_anchor_s(logTable, alignParams)
% TASK_SYNC_ANCHOR_S - Task time of the alignment burst
%
% Variables:
%   logTable    - timestampMs, event, value
%   alignParams - procedure and filePath from read_alignment_parameters
%
% Goal:
%   Pair SYNC value 1 with the following value 2. The pulse center is the
%   midpoint. Pulses closer than 1 s belong to one burst (within-burst
%   spacing is ~0.2 s; bursts are ~5.5 s apart). The burst center is the
%   mean of those pulse centers, matching neural_burst_center_s.
%
% Returns:
%   taskAnchorS - Anchor burst center, seconds on the task clock

syncMask = strtrim(logTable.event) == "SYNC";
syncMs = logTable.timestampMs(syncMask);
syncVal = logTable.value(syncMask);
pairIdx = find(abs(syncVal(1:end-1) - 1) < 1e-6 & abs(syncVal(2:end) - 2) < 1e-6);
if isempty(pairIdx)
  error('alignment_interval_task_events:NoSync', ...
    'No SYNC pulse pairs in the interval log for %s.', alignParams.filePath);
end

pulseCenterMs = (syncMs(pairIdx) + syncMs(pairIdx + 1)) / 2;
% A gap above 1 s starts a new burst
burstId = cumsum([true; diff(pulseCenterMs) > 1000]);
pulseCount = accumarray(burstId, 1);
burstCenterMs = accumarray(burstId, pulseCenterMs, [], @mean);

anchorIdx = 1;
if strcmp(alignParams.procedure, 'fivePulseBurst')
  fiveIdx = find(pulseCount == 5, 1, 'first');
  if ~isempty(fiveIdx)
    anchorIdx = fiveIdx;
  end
end
taskAnchorS = burstCenterMs(anchorIdx) / 1000;
end
