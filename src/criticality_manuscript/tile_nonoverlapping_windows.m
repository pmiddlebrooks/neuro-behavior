function [winStart, winEnd, winCenter, sweepOffset] = tile_nonoverlapping_windows( ...
    rangeStart, rangeEnd, windowSize, tileStep)
% TILE_NONOVERLAPPING_WINDOWS - Multi-sweep non-overlapping window tiles
%
% Variables:
%   rangeStart - Analysis start (s)
%   rangeEnd   - Analysis end (s)
%   windowSize - Window length (s)
%   tileStep   - Offset step between sweeps (s). Default 1.
%
% Goal:
%   For offset = 0, tileStep, ..., windowSize-tileStep, start at
%   rangeStart+offset and tile windows of length windowSize with step
%   windowSize. A leftover tail shorter than windowSize is dropped.
%   Windows from different sweeps may overlap; windows within one sweep
%   do not.
%
% Returns:
%   winStart, winEnd, winCenter - Column vectors of window edges / centers
%   sweepOffset                 - Offset (s) of the sweep that produced each window

if nargin < 4 || isempty(tileStep)
  tileStep = 1;
end
if ~(isfinite(rangeStart) && isfinite(rangeEnd) && rangeEnd > rangeStart)
  error('tile_nonoverlapping_windows:BadRange', ...
    'rangeEnd must be greater than rangeStart.');
end
if ~(isscalar(windowSize) && isfinite(windowSize) && windowSize > 0)
  error('tile_nonoverlapping_windows:BadWindow', ...
    'windowSize must be a positive scalar.');
end
if ~(isscalar(tileStep) && isfinite(tileStep) && tileStep > 0)
  error('tile_nonoverlapping_windows:BadStep', ...
    'tileStep must be a positive scalar.');
end

offsetList = 0:tileStep:(windowSize - tileStep);
if isempty(offsetList)
  offsetList = 0;
end

winStart = zeros(0, 1);
winEnd = zeros(0, 1);
sweepOffset = zeros(0, 1);
timeTol = 1e-9;

for iOffset = 1:numel(offsetList)
  thisOffset = offsetList(iOffset);
  tStart = rangeStart + thisOffset;
  while (tStart + windowSize) <= (rangeEnd + timeTol)
    winStart(end + 1, 1) = tStart; %#ok<AGROW>
    winEnd(end + 1, 1) = tStart + windowSize; %#ok<AGROW>
    sweepOffset(end + 1, 1) = thisOffset; %#ok<AGROW>
    tStart = tStart + windowSize;
  end
end

winCenter = (winStart + winEnd) / 2;
end
