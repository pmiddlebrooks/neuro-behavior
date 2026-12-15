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
%   Put bout edges on the same clock as realign_spike_times.
%   fivePulseBurst rezeros at the burst:
%       bout = (bout_s - camera_burst_center_s) / slope
%   firstSyncPulse maps camera time onto seconds from the first neural sample,
%   using the file's camera equation with neural_start_s = 0:
%       bout = neural_burst_center_s + (bout_s - camera_burst_center_s) / slope
%
% Returns:
%   startSAligned - Bout starts on the spike clock for this procedure
%   endSAligned   - Bout ends on that same clock

if nargin < 3 || isempty(alignParams)
  error('realign_bout_times:MissingParams', ...
    'alignParams from read_alignment_parameters is required.');
end

startFromAnchor = (startS - alignParams.cameraBurstCenterS) / alignParams.slope;
endFromAnchor = (endS - alignParams.cameraBurstCenterS) / alignParams.slope;
switch alignParams.procedure
  case 'firstSyncPulse'
    startSAligned = alignParams.neuralBurstCenterS + startFromAnchor;
    endSAligned = alignParams.neuralBurstCenterS + endFromAnchor;
  case 'fivePulseBurst'
    startSAligned = startFromAnchor;
    endSAligned = endFromAnchor;
  otherwise
    error('realign_bout_times:UnknownProcedure', ...
      'Unknown alignment procedure "%s".', alignParams.procedure);
end
end
