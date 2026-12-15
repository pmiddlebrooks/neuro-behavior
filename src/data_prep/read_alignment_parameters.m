function alignParams = read_alignment_parameters(sessionFolder)
% READ_ALIGNMENT_PARAMETERS - Load alignment/alignment_parameters.txt
%
% Variables:
%   sessionFolder - Session directory that may contain an alignment folder
%
% Goal:
%   Read the Bonsai sync-burst parameters when this subject/session was
%   aligned to camera time. Sessions without that file are unchanged.
%
% Returns:
%   alignParams - Struct with slope, cameraBurstCenterS, neuralBurstCenterS,
%                 procedure, neuralStartS, and filePath. [] when the file
%                 is absent.
%
% Both file versions write the same equations:
%   spike_neural_from_start = spike_np_tick / np_clock_freq - neural_start_s
%   camera_time = camera_burst_center_s
%                 + (spike_neural_from_start - neural_burst_center_s) * slope
% np_clock_freq is 30 kHz (opts.fsSpike), set on npClockFreqHz before
% realign_spike_times. spike_np_tick is the sample index in spike_times.npy.
%
% procedure 'fivePulseBurst' (comment: confirmed 5-pulse start burst):
%   neural_start_s is neural_burst_center_s, so both streams are rezeroed
%   at that burst.
% procedure 'firstSyncPulse' (comment: first matched sync pulse, neural
%   start = first sample of the probe/neural clock file):
%   neural_start_s is 0 on the spike_times.npy clock. Spikes stay in seconds
%   from that first sample. Bout times are mapped onto that same clock.

alignParams = [];
if nargin < 1 || isempty(sessionFolder)
  return;
end

paramFile = fullfile(sessionFolder, 'alignment', 'alignment_parameters.txt');
if ~isfile(paramFile)
  return;
end

rawText = fileread(paramFile);
lines = regexp(rawText, '\r\n|\n|\r', 'split');
parsed = struct();
for iLine = 1:numel(lines)
  line = strtrim(lines{iLine});
  if isempty(line) || startsWith(line, '#')
    continue;
  end
  parts = regexp(line, '^(\S+)\s+(\S+)$', 'tokens', 'once');
  if isempty(parts)
    error('read_alignment_parameters:BadLine', ...
      'Could not parse alignment line in %s: %s', paramFile, line);
  end
  value = str2double(parts{2});
  if ~isfinite(value)
    error('read_alignment_parameters:BadValue', ...
      'Alignment value for %s is not numeric in %s', parts{1}, paramFile);
  end
  parsed.(matlab.lang.makeValidName(parts{1})) = value;
end

requiredFields = {'slope', 'camera_burst_center_s', 'neural_burst_center_s'};
for iField = 1:numel(requiredFields)
  fieldName = requiredFields{iField};
  if ~isfield(parsed, fieldName)
    error('read_alignment_parameters:MissingField', ...
      'alignment_parameters.txt is missing %s (%s)', fieldName, paramFile);
  end
end
if parsed.slope == 0
  error('read_alignment_parameters:ZeroSlope', ...
    'alignment slope is 0 in %s', paramFile);
end

[procedure, neuralStartS] = alignment_file_procedure(rawText, parsed.neural_burst_center_s);

alignParams = struct();
alignParams.slope = parsed.slope;
alignParams.cameraBurstCenterS = parsed.camera_burst_center_s;
alignParams.neuralBurstCenterS = parsed.neural_burst_center_s;
alignParams.procedure = procedure;
alignParams.neuralStartS = neuralStartS;
alignParams.filePath = paramFile;
end

function [procedure, neuralStartS] = alignment_file_procedure(rawText, neuralBurstCenterS)
% ALIGNMENT_FILE_PROCEDURE - Which alignment_parameters.txt instructions apply
%
% Variables:
%   rawText             - Full text of alignment_parameters.txt
%   neuralBurstCenterS  - neural_burst_center_s from that file
%
% Goal:
%   A confirmed 5-pulse burst uses that burst as neural_start_s.
%   A first-sync-pulse file uses the first neural sample as neural_start_s
%   (0 on spike_times.npy). "No 5-pulse" is checked first so that phrase
%   is not read as a confirmed burst.
%
% Returns:
%   procedure    - 'fivePulseBurst' or 'firstSyncPulse'
%   neuralStartS - Seconds subtracted from spike_np_tick / np_clock_freq

textLower = lower(rawText);
noFivePulse = contains(textLower, 'no 5-pulse');
confirmedBurst = contains(textLower, 'confirmed 5-pulse');
firstSample = contains(textLower, 'first sample of the');
firstPulse = contains(textLower, 'first matched sync');

if noFivePulse || firstSample || firstPulse
  procedure = 'firstSyncPulse';
  neuralStartS = 0;
  return;
end
if confirmedBurst
  procedure = 'fivePulseBurst';
  neuralStartS = neuralBurstCenterS;
  return;
end
error('read_alignment_parameters:UnknownProcedure', ...
  ['alignment_parameters.txt is neither a confirmed 5-pulse burst nor a ', ...
   'first-sync-pulse file.']);
end
