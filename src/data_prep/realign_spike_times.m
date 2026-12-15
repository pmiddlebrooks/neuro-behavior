function spikeNeuralFromStart = realign_spike_times(spikeNpTick, alignParams)
% REALIGN_SPIKE_TIMES - Rezero spike times on the sync-burst neural clock
%
% Variables:
%   spikeNpTick - Spike times from spike_times.npy (sample indices)
%   alignParams - Struct from read_alignment_parameters, with npClockFreqHz
%                 (30 kHz, opts.fsSpike) and neuralStartS set for the file's
%                 procedure.
%
% Goal:
%   spike_neural_from_start = spike_np_tick / np_clock_freq - neural_start_s
%   fivePulseBurst: neural_start_s is the burst center (t = 0 at the burst).
%   firstSyncPulse: neural_start_s is 0 (t = 0 at the first spike sample).
%
% Returns:
%   spikeNeuralFromStart - Spike times in seconds after the sync burst

if nargin < 2 || isempty(alignParams)
  error('realign_spike_times:MissingParams', ...
    'alignParams from read_alignment_parameters is required.');
end
if ~isfield(alignParams, 'npClockFreqHz') || isempty(alignParams.npClockFreqHz) ...
    || ~isfinite(alignParams.npClockFreqHz) || alignParams.npClockFreqHz <= 0
  error('realign_spike_times:MissingRate', ...
    'alignParams.npClockFreqHz must be the spike sampling rate (30 kHz).');
end

spikeNeuralFromStart = double(spikeNpTick) / alignParams.npClockFreqHz ...
  - alignParams.neuralStartS;
end
