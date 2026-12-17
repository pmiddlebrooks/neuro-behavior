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
%                 procedure, neuralStartS (always 0 on this clock),
%                 sessionFolder, filePath, and clockMap. [] when the file
%                 is absent.
%
% The file's np_clock_freq is the 250 MHz acquisition clock, not 30 kHz.
% spike_neural_from_start is seconds from the first neural-clock sample:
%   (np_clock[sample] - np_clock[0]) / np_clock_freq
% which is sample/fsHz when the clock is the straight line in
% alignment/clock_map.json. neural_start_s on that clock is 0 for both the
% confirmed 5-pulse file and the first-sync file. neural_burst_center_s is
% an anchor on the same clock, not a second zero:
%   ephys_s = neural_burst_center_s
%     + (camera_s - camera_burst_center_s) / slope
% camera_s is seconds from the first camera timestamp. bouts.csv start_s
% (frame/container fps) is not that quantity. align_neural_and_camera_times
% converts spike sample indices and decoded frame indices.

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

[procedure, neuralStartS] = alignment_file_procedure(rawText);

sessionFolder = fileparts(fileparts(paramFile));
alignParams = struct();
alignParams.slope = parsed.slope;
alignParams.cameraBurstCenterS = parsed.camera_burst_center_s;
alignParams.neuralBurstCenterS = parsed.neural_burst_center_s;
alignParams.procedure = procedure;
alignParams.neuralStartS = neuralStartS;
alignParams.sessionFolder = sessionFolder;
alignParams.filePath = paramFile;
alignParams.clockMap = read_clock_map(sessionFolder);
end

function [procedure, neuralStartS] = alignment_file_procedure(rawText)
% ALIGNMENT_FILE_PROCEDURE - Which alignment_parameters.txt instructions apply
%
% Variables:
%   rawText - Full text of alignment_parameters.txt
%
% Goal:
%   Record which anchor the file was written from. Both anchors are already
%   seconds from the first neural-clock sample, so neural_start_s is 0
%   either way. "No 5-pulse" is checked first so that phrase is not read
%   as a confirmed burst.
%
% Returns:
%   procedure    - 'fivePulseBurst' or 'firstSyncPulse'
%   neuralStartS - 0. Spike times are not shifted to the burst.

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
  neuralStartS = 0;
  return;
end
error('read_alignment_parameters:UnknownProcedure', ...
  ['alignment_parameters.txt is neither a confirmed 5-pulse burst nor a ', ...
   'first-sync-pulse file.']);
end

function clockMap = read_clock_map(sessionFolder)
% READ_CLOCK_MAP - alignment/clock_map.json sample rate and camera period
%
% Variables:
%   sessionFolder - Session directory that holds alignment/
%
% Goal:
%   Load the compact clock used when the raw np*-clock*.raw and
%   camera-timestamp files are not in this folder. [] when the json is
%   absent; align_neural_and_camera_times then requires the raw clock.
%
% Returns:
%   clockMap - Struct with fsHz, cameraPeriodS, gap lists, and filePath

clockMap = [];
mapFile = fullfile(sessionFolder, 'alignment', 'clock_map.json');
if ~isfile(mapFile)
  return;
end
clockMap = jsondecode(fileread(mapFile));
clockMap.filePath = mapFile;
end
