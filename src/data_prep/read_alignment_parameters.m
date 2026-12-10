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
%                 and filePath. [] when the file is absent.
%
% File equations (comments in alignment_parameters.txt):
%   spike_neural_from_start = spike_np_tick / np_clock_freq - neural_start_s
%   camera_time = camera_burst_center_s + neural_from_burst * slope
% neural_start_s is neural_burst_center_s. np_clock_freq is not in this file.
% It is the spike sampling rate, read from params.py (sample_rate) by
% read_spike_sampling_rate and stored on alignParams.npClockFreqHz before
% realign_spike_times. spike_np_tick is the sample index in spike_times.npy.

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

alignParams = struct();
alignParams.slope = parsed.slope;
alignParams.cameraBurstCenterS = parsed.camera_burst_center_s;
alignParams.neuralBurstCenterS = parsed.neural_burst_center_s;
alignParams.filePath = paramFile;
end
