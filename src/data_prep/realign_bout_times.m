function [startSAligned, endSAligned] = realign_bout_times(startS, endS, alignParams)
% REALIGN_BOUT_TIMES - Rezero bout times onto the sync-burst neural clock
%
% Variables:
%   startS      - bouts.csv start_s, seconds from the camera recording start
%   endS        - bouts.csv end_s, seconds from the camera recording start
%   alignParams - Struct from read_alignment_parameters (slope,
%                 cameraBurstCenterS, neuralBurstCenterS)
%
% Goal:
%   Put bout edges on the same zero as realign_spike_times. The alignment
%   file maps a neural offset from the burst onto camera time:
%       camera_s = camera_burst_center_s + neural_from_burst * slope
%   Inverting that puts camera bout times on the neural burst zero:
%       bout_neural_from_start = (bout_s - camera_burst_center_s) / slope
%
% Returns:
%   startSAligned - Bout starts in seconds after the sync burst
%   endSAligned   - Bout ends in seconds after the sync burst

if nargin < 3 || isempty(alignParams)
  error('realign_bout_times:MissingParams', ...
    'alignParams from read_alignment_parameters is required.');
end

startSAligned = (startS - alignParams.cameraBurstCenterS) / alignParams.slope;
endSAligned = (endS - alignParams.cameraBurstCenterS) / alignParams.slope;
end
