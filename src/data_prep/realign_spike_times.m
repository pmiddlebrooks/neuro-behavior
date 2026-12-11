function spikeNeuralFromStart = realign_spike_times(spikeNpTick, alignParams)
% REALIGN_SPIKE_TIMES - Rezero spike times on the sync-burst neural clock
%
% Variables:
%   spikeNpTick - Spike times from spike_times.npy (sample indices)
%   alignParams - Struct from read_alignment_parameters, with npClockFreqHz
%                 set to the spike sampling rate (30 kHz, opts.fsSpike).
%                 neural_start_s is neuralBurstCenterS.
%
% Goal:
%   spike_neural_from_start = spike_np_tick / np_clock_freq - neural_start_s
%   np_clock_freq is 30 kHz. t = 0 is the matched 5-pulse burst.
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
  - alignParams.neuralBurstCenterS;
end
