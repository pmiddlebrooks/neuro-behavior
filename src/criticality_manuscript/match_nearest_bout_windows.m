function [matchIdx, matchJs] = match_nearest_bout_windows( ...
    intervalOcc, intervalSession, intervalStart, intervalEnd, ...
    spontOcc, spontSession, spontStart, spontEnd, matchJsCutoff)
% MATCH_NEAREST_BOUT_WINDOWS - Greedy nearest spontaneous match per interval window
%
% Variables:
%   intervalOcc, intervalSession, intervalStart, intervalEnd
%                  - Kept interval windows for one distribution type
%   spontOcc, spontSession, spontStart, spontEnd
%                  - Candidate spontaneous windows (all sweeps)
%   matchJsCutoff  - Maximum Jensen-Shannon divergence for a match
%
% Goal:
%   Pair each kept interval window with the nearest unused spontaneous
%   window whose JS divergence is at most matchJsCutoff. Assignment is
%   greedy by increasing JS. Kept spontaneous matches must be
%   non-overlapping within a session.
%
% Returns:
%   matchIdx - Spontaneous candidate index for each interval window; 0 if none
%   matchJs  - JS divergence of that match; NaN if none

nInterval = size(intervalOcc, 1);
nSpont = size(spontOcc, 1);
matchIdx = zeros(nInterval, 1);
matchJs = nan(nInterval, 1);
if nInterval < 1 || nSpont < 1
  return;
end
if numel(intervalStart) ~= nInterval || numel(intervalEnd) ~= nInterval ...
    || numel(session_ids(intervalSession)) ~= nInterval
  error('match_nearest_bout_windows:SizeMismatch', ...
    'Interval session / start / end must have one entry per interval window.');
end
spontSessionId = session_ids(spontSession);
spontStart = spontStart(:);
spontEnd = spontEnd(:);

pairInterval = zeros(0, 1);
pairSpont = zeros(0, 1);
pairJs = zeros(0, 1);
for iInterval = 1:nInterval
  jsVals = jensen_shannon_divergence(spontOcc, intervalOcc(iInterval, :));
  okMatch = isfinite(jsVals) & jsVals <= matchJsCutoff;
  hitIdx = find(okMatch);
  if isempty(hitIdx)
    continue;
  end
  pairInterval = [pairInterval; repmat(iInterval, numel(hitIdx), 1)]; %#ok<AGROW>
  pairSpont = [pairSpont; hitIdx]; %#ok<AGROW>
  pairJs = [pairJs; jsVals(hitIdx)]; %#ok<AGROW>
end
if isempty(pairJs)
  return;
end

[~, order] = sort(pairJs, 'ascend');
pairInterval = pairInterval(order);
pairSpont = pairSpont(order);
pairJs = pairJs(order);

usedInterval = false(nInterval, 1);
usedSpont = false(nSpont, 1);
keptSpontIdx = zeros(0, 1);

for iPair = 1:numel(pairJs)
  iInterval = pairInterval(iPair);
  iSpont = pairSpont(iPair);
  if usedInterval(iInterval) || usedSpont(iSpont)
    continue;
  end
  if spont_overlaps_kept(iSpont, keptSpontIdx, spontSessionId, spontStart, spontEnd)
    continue;
  end
  usedInterval(iInterval) = true;
  usedSpont(iSpont) = true;
  matchIdx(iInterval) = iSpont;
  matchJs(iInterval) = pairJs(iPair);
  keptSpontIdx(end + 1, 1) = iSpont; %#ok<AGROW>
end
end

function tf = spont_overlaps_kept(thisIdx, keptIdx, spontSessionId, spontStart, spontEnd)
% SPONT_OVERLAPS_KEPT - True if this spontaneous window overlaps a kept match

tf = false;
if isempty(keptIdx)
  return;
end
sameSession = spontSessionId(keptIdx) == spontSessionId(thisIdx);
keptSame = keptIdx(sameSession);
if isempty(keptSame)
  return;
end
tf = any(spontStart(thisIdx) < spontEnd(keptSame) & spontEnd(thisIdx) > spontStart(keptSame));
end

function ids = session_ids(sessionKey)
% SESSION_IDS - Numeric ids for overlap tests

if isnumeric(sessionKey) || islogical(sessionKey)
  ids = double(sessionKey(:));
  return;
end
if isstring(sessionKey) || ischar(sessionKey)
  sessionKey = cellstr(sessionKey);
end
[~, ~, ids] = unique(sessionKey(:), 'stable');
ids = double(ids);
end
