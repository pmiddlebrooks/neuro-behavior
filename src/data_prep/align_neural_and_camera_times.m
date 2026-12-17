function [spikeEphysS, startSAligned, endSAligned] = align_neural_and_camera_times( ...
    spikeSamples, behaviorTime, behaviorTimeEnd, alignParams)
% ALIGN_NEURAL_AND_CAMERA_TIMES - Put spikes and behavior on the ephys clock
%
% Variables:
%   spikeSamples    - spike_times.npy sample indices (0 = first neural-clock
%                     sample). [] when only behavior times are converted
%   behaviorTime    - Bout starts. Frame indices when alignParams.inputTime
%                     is 'frame'. Camera-timestamp seconds from the first
%                     camera timestamp when inputTime is 'camera'. [] to skip
%   behaviorTimeEnd - Bout ends, same units as behaviorTime. For 'frame',
%                     this is the exclusive end frame (FERAL end_frame + 1)
%   alignParams     - Struct from read_alignment_parameters, including
%                     clockMap when alignment/clock_map.json is present
%
% Goal:
%   Match HsuPaper/scripts/bonsai_loader.py and
%   Aden/code/alignment/align_session.py. Both streams are seconds from the
%   first neural-clock sample:
%       spike_s  = (np_clock[sample] - np_clock[0]) / 250e6
%                = sample / fsHz on a straight-line clock
%       ephys_s  = neural_burst_center_s
%                + (camera_s - camera_burst_center_s) / slope
%   camera_s is seconds from the first camera timestamp of that decoded
%   frame, not frame/container_fps. FERAL bouts.csv start_s is
%   frame/container_fps. On Rig2 the container rate is 60 fps and the
%   timestamps run at 59.637 fps, so start_s is 56 s early by 2.6 h.
%   sample/30000 is a separate error (186 ms on that session, 41 ms on
%   Archimedes 2026-05-19). neural_burst_center_s is an anchor on this
%   clock for both the 5-pulse file and the first-sync file. It is not
%   subtracted from the spike times.
%
% Returns:
%   spikeEphysS   - Spike times in ephys seconds ([] if spikeSamples was [])
%   startSAligned - Bout starts on that clock ([] if behaviorTime was [])
%   endSAligned   - Bout ends on that clock

if nargin < 4 || isempty(alignParams)
  error('align_neural_and_camera_times:MissingParams', ...
    'alignParams from read_alignment_parameters is required.');
end

spikeEphysS = [];
if nargin >= 1 && ~isempty(spikeSamples)
  spikeEphysS = spike_samples_to_ephys_s(spikeSamples, alignParams);
end

startSAligned = [];
endSAligned = [];
if nargin < 3 || (isempty(behaviorTime) && isempty(behaviorTimeEnd))
  return;
end

inputTime = 'frame';
if isfield(alignParams, 'inputTime') && ~isempty(alignParams.inputTime)
  inputTime = alignParams.inputTime;
end
switch inputTime
  case 'frame'
    startSAligned = camera_frames_to_ephys_s(behaviorTime, alignParams);
    endSAligned = camera_frames_to_ephys_s(behaviorTimeEnd, alignParams);
  case 'camera'
    startSAligned = camera_seconds_to_ephys_s(behaviorTime, alignParams);
    endSAligned = camera_seconds_to_ephys_s(behaviorTimeEnd, alignParams);
  otherwise
    error('align_neural_and_camera_times:UnknownInput', ...
      'alignParams.inputTime must be ''frame'' or ''camera'', not "%s".', inputTime);
end
end

function spikeEphysS = spike_samples_to_ephys_s(spikeSamples, alignParams)
% SPIKE_SAMPLES_TO_EPHYS_S - Kilosort sample index to ephys seconds
%
% Variables:
%   spikeSamples - spike_times.npy indices, 0 at the first neural-clock sample
%   alignParams  - Alignment struct. Uses a np*-clock*.raw in the session
%                  folder when one is present, otherwise clockMap knots
%                  (clockSample, clockEphysS) or clockMap.fsHz
%
% Goal:
%   bonsai_loader.samples_to_s. The 30 kHz index is not that clock.
%
% Returns:
%   spikeEphysS - Seconds from the first neural-clock sample

spikeSamples = double(spikeSamples(:));
clockFile = neural_clock_file(alignParams.sessionFolder);
if ~isempty(clockFile)
  spikeEphysS = ephys_s_from_clock_file(spikeSamples, clockFile, alignParams);
  return;
end
if isfield(alignParams, 'clockMap') && isstruct(alignParams.clockMap)
  knotSample = clock_map_vector(alignParams.clockMap, 'clockSample');
  knotEphysS = clock_map_vector(alignParams.clockMap, 'clockEphysS');
  if ~isempty(knotSample)
    if numel(knotSample) ~= numel(knotEphysS) || numel(knotSample) < 2
      error('align_neural_and_camera_times:BadClockKnots', ...
        'clock_map.json clockSample and clockEphysS must be equal lists of length >= 2.');
    end
    spikeEphysS = interp1(knotSample(:), knotEphysS(:), spikeSamples, 'linear', 'extrap');
    return;
  end
end
if ~isfield(alignParams, 'clockMap') || isempty(alignParams.clockMap) ...
    || ~isfield(alignParams.clockMap, 'fsHz') || alignParams.clockMap.fsHz <= 0
  error('align_neural_and_camera_times:NoNeuralClock', ...
    ['No np*-clock*.raw or alignment/clock_map.json fsHz for %s. ', ...
     'sample/30000 is not the ephys clock used by bonsai_loader.'], ...
    alignParams.sessionFolder);
end
spikeEphysS = spikeSamples / alignParams.clockMap.fsHz;
end

function spikeEphysS = ephys_s_from_clock_file(spikeSamples, clockFile, alignParams)
% EPHYS_S_FROM_CLOCK_FILE - Per-sample neural clock lookup
%
% Variables:
%   spikeSamples - 0-based sample indices
%   clockFile    - np*-clock*.raw, one int64 tick per sample
%   alignParams  - clockMap.npClockFreqHz when set, else 250 MHz
%
% Goal:
%   t = (tick(sample) - tick(0)) / np_clock_freq, extrapolating past the
%   last stored sample with the last inter-sample interval.
%
% Returns:
%   spikeEphysS - Seconds from the first sample

clockHz = 250e6;
if isfield(alignParams, 'clockMap') && ~isempty(alignParams.clockMap) ...
    && isfield(alignParams.clockMap, 'npClockFreqHz') ...
    && alignParams.clockMap.npClockFreqHz > 0
  clockHz = alignParams.clockMap.npClockFreqHz;
end

fileInfo = dir(clockFile);
nSamples = fileInfo.bytes / 8;
if nSamples < 2 || nSamples ~= floor(nSamples)
  error('align_neural_and_camera_times:BadClock', ...
    'Neural clock %s is not a list of 8-byte ticks.', clockFile);
end
clockMap = memmapfile(clockFile, 'Format', 'int64', 'Writable', false);
ticks = clockMap.Data;
firstTick = double(ticks(1));
sampleIndex = spikeSamples + 1;
spikeEphysS = nan(size(sampleIndex));
inside = sampleIndex >= 1 & sampleIndex <= nSamples;
if any(inside)
  spikeEphysS(inside) = (double(ticks(sampleIndex(inside))) - firstTick) / clockHz;
end
if any(~inside)
  lastTick = double(ticks(nSamples));
  previousTick = double(ticks(nSamples - 1));
  spikeEphysS(~inside) = (lastTick - firstTick ...
    + (sampleIndex(~inside) - nSamples) * (lastTick - previousTick)) / clockHz;
end
end

function ephysS = camera_frames_to_ephys_s(frameIndex, alignParams)
% CAMERA_FRAMES_TO_EPHYS_S - Decoded frame index to ephys seconds
%
% Variables:
%   frameIndex  - 0-based decoded-frame index (FERAL start_frame, or
%                 end_frame + 1 for the exclusive end)
%   alignParams - slope, burst centers, and clockMap camera period / gaps
%
% Goal:
%   bonsai_loader.frames_to_s. Frame i uses camera timestamp row i.
%   clock_map.json stores that row as a constant period plus the long
%   intervals (dropped frames), which matches the timestamp file to
%   < 1 ms on these sessions (about 5 ms on the 21 h EY9166 recordings).
%
% Returns:
%   ephysS - Seconds from the first neural-clock sample

frameIndex = double(frameIndex(:));
cameraS = camera_seconds_from_frames(frameIndex, alignParams);
ephysS = camera_seconds_to_ephys_s(cameraS, alignParams);
end

function cameraS = camera_seconds_from_frames(frameIndex, alignParams)
% CAMERA_SECONDS_FROM_FRAMES - Frame index to seconds from the first timestamp
%
% Variables:
%   frameIndex  - 0-based decoded frame index
%   alignParams - clockMap.cameraPeriodS, cameraGapFrame, cameraGapExtraS
%
% Goal:
%   camera_s = frame * period, plus each gap's extra seconds once the
%   frame is past that gap. The gap index is the frame before the long
%   interval, matching np.diff on the timestamp vector.
%
% Returns:
%   cameraS - Seconds from camera timestamp 0

if ~isfield(alignParams, 'clockMap') || isempty(alignParams.clockMap) ...
    || ~isfield(alignParams.clockMap, 'cameraPeriodS') ...
    || alignParams.clockMap.cameraPeriodS <= 0
  error('align_neural_and_camera_times:NoCameraClock', ...
    ['No alignment/clock_map.json camera period for %s. ', ...
     'bouts.csv start_s is frame/container_fps and is not camera-timestamp time.'], ...
    alignParams.sessionFolder);
end
cameraS = frameIndex * alignParams.clockMap.cameraPeriodS;
gapFrame = clock_map_vector(alignParams.clockMap, 'cameraGapFrame');
gapExtra = clock_map_vector(alignParams.clockMap, 'cameraGapExtraS');
if isempty(gapFrame)
  return;
end
if numel(gapFrame) ~= numel(gapExtra)
  error('align_neural_and_camera_times:BadCameraGaps', ...
    'clock_map.json cameraGapFrame and cameraGapExtraS differ in length (%s).', ...
    alignParams.clockMap.filePath);
end
% frames after the gap index include that interval's extra duration
pastGap = frameIndex > gapFrame(:)';
cameraS = cameraS + pastGap * gapExtra(:);
end

function ephysS = camera_seconds_to_ephys_s(cameraS, alignParams)
% CAMERA_SECONDS_TO_EPHYS_S - Camera-timestamp seconds to ephys seconds
%
% Variables:
%   cameraS     - Seconds from the first camera timestamp
%   alignParams - slope, cameraBurstCenterS, neuralBurstCenterS
%
% Goal:
%   Inverse of the line written in alignment_parameters.txt:
%     camera = camera_burst + (ephys - neural_burst) * slope
%   slope in that file is camera-seconds per ephys-second (1/fit slope).
%
% Returns:
%   ephysS - Seconds from the first neural-clock sample

if alignParams.slope == 0
  error('align_neural_and_camera_times:ZeroSlope', ...
    'alignment slope is 0 in %s', alignParams.filePath);
end
ephysS = alignParams.neuralBurstCenterS ...
  + (cameraS - alignParams.cameraBurstCenterS) / alignParams.slope;
end

function values = clock_map_vector(clockMap, fieldName)
% CLOCK_MAP_VECTOR - Numeric row from clock_map.json, or []
%
% Variables:
%   clockMap  - Struct from jsondecode
%   fieldName - Field to read
%
% Goal:
%   jsondecode turns one-element and empty JSON arrays into scalars or
%   empty arrays. Callers need a row vector or [].
%
% Returns:
%   values - Row vector, [] when the field is missing or empty

values = [];
if ~isfield(clockMap, fieldName) || isempty(clockMap.(fieldName))
  return;
end
values = double(clockMap.(fieldName)(:))';
end

function clockFile = neural_clock_file(sessionFolder)
% NEURAL_CLOCK_FILE - np*-clock*.raw in the session folder, or []
%
% Variables:
%   sessionFolder - Session directory
%
% Goal:
%   Prefer the per-sample clock over the straight-line fsHz in clock_map.json.
%
% Returns:
%   clockFile - Full path, or [] when the session has no clock raw

clockFile = '';
if nargin < 1 || isempty(sessionFolder)
  return;
end
matches = dir(fullfile(sessionFolder, 'np*-clock*.raw'));
if isempty(matches)
  return;
end
if numel(matches) > 1
  names = {matches.name};
  np2 = find(contains(names, 'np2-a'), 1, 'first');
  if ~isempty(np2)
    matches = matches(np2);
  else
    matches = matches(1);
  end
end
clockFile = fullfile(matches(1).folder, matches(1).name);
end
