function [spikeNeuralFromStart, startSAligned, endSAligned] = align_neural_and_camera_times( ...
    spikeNpTick, startS, endS, alignParams)
% ALIGN_NEURAL_AND_CAMERA_TIMES - Apply alignment_parameters.txt to both clocks
%
% Variables:
%   spikeNpTick - spike_times.npy sample indices. [] if spikeNeuralFromStart
%                 is already on alignParams (behavior load after the spike load)
%   startS      - bouts.csv start_s, camera/behavior seconds. [] to skip bouts
%   endS        - bouts.csv end_s. [] to skip bouts
%   alignParams - Struct from read_alignment_parameters, with npClockFreqHz
%                 (30 kHz, opts.fsSpike). Optional spikeNeuralFromStart when
%                 spikeNpTick is empty
%
% Goal:
%   One place for both lines in alignment_parameters.txt. Called only when
%   that file exists.
%       spike_neural_from_start = spike_np_tick / np_clock_freq - neural_start_s
%       camera_time = camera_burst_center_s
%         + (spike_neural_from_start - neural_burst_center_s) * slope
%   fivePulseBurst: neural_start_s is neural_burst_center_s, so the carried
%   spike time is already (time from recording start - neural_burst_center_s).
%   firstSyncPulse: neural_start_s is 0 (first spike sample).
%   start_s and end_s are camera_time. They are rearranged onto
%   spike_neural_from_start. Camera-named quantities are behavior.
%
% Returns:
%   spikeNeuralFromStart - Spike times in seconds on this procedure's clock
%   startSAligned        - Bout starts on that clock ([] if startS was empty)
%   endSAligned          - Bout ends on that clock ([] if endS was empty)

if nargin < 4 || isempty(alignParams)
  error('align_neural_and_camera_times:MissingParams', ...
    'alignParams from read_alignment_parameters is required.');
end
if ~isfield(alignParams, 'npClockFreqHz') || isempty(alignParams.npClockFreqHz) ...
    || ~isfinite(alignParams.npClockFreqHz) || alignParams.npClockFreqHz <= 0
  error('align_neural_and_camera_times:MissingRate', ...
    'alignParams.npClockFreqHz must be the spike sampling rate (30 kHz).');
end

if nargin < 1 || isempty(spikeNpTick)
  if ~isfield(alignParams, 'spikeNeuralFromStart') || isempty(alignParams.spikeNeuralFromStart)
    error('align_neural_and_camera_times:MissingSpikes', ...
      ['Pass spike_times.npy sample indices, or alignParams.spikeNeuralFromStart ', ...
      'from an earlier call.']);
  end
  spikeNeuralFromStart = alignParams.spikeNeuralFromStart(:);
else
  spikeNeuralFromStart = double(spikeNpTick(:)) / alignParams.npClockFreqHz ...
    - alignParams.neuralStartS;
end

startSAligned = [];
endSAligned = [];
if nargin < 3 || (isempty(startS) && isempty(endS))
  return;
end

finiteSpike = find(isfinite(spikeNeuralFromStart), 1, 'first');
if isempty(finiteSpike)
  error('align_neural_and_camera_times:MissingSpikes', ...
    'spikeNeuralFromStart has no finite spike times.');
end
spikeRef = spikeNeuralFromStart(finiteSpike);
cameraRef = camera_time_from_spike(spikeRef, alignParams);

% camera_time - camera_ref = (spike_neural_from_start - spike_ref) * slope
startSAligned = spikeRef + (startS - cameraRef) / alignParams.slope;
endSAligned = spikeRef + (endS - cameraRef) / alignParams.slope;
end

function cameraTime = camera_time_from_spike(spikeNeuralFromStart, alignParams)
% CAMERA_TIME_FROM_SPIKE - Second alignment_parameters.txt equation
%
% Variables:
%   spikeNeuralFromStart - Seconds after neural_start_s
%   alignParams          - procedure, slope, cameraBurstCenterS, neuralBurstCenterS
%
% Goal:
%   camera_time = camera_burst_center_s
%     + (spike_neural_from_start - neural_burst_center_s) * slope
%   with spike_neural_from_start measured from the recording start.
%   fivePulseBurst has already removed neural_burst_center_s, so that
%   difference is spikeNeuralFromStart. firstSyncPulse has not.
%
% Returns:
%   cameraTime - Behavior/camera time of this spike

switch alignParams.procedure
  case 'firstSyncPulse'
    cameraTime = alignParams.cameraBurstCenterS ...
      + (spikeNeuralFromStart - alignParams.neuralBurstCenterS) * alignParams.slope;
  case 'fivePulseBurst'
    cameraTime = alignParams.cameraBurstCenterS ...
      + spikeNeuralFromStart * alignParams.slope;
  otherwise
    error('align_neural_and_camera_times:UnknownProcedure', ...
      'Unknown alignment procedure "%s".', alignParams.procedure);
end
end
