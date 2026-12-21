function keepMask = select_nonoverlapping_windows(sessionKey, winStart, winEnd, ...
    score, higherIsBetter)
% SELECT_NONOVERLAPPING_WINDOWS - Greedy keep of best non-overlapping windows
%
% Variables:
%   sessionKey      - Session id per window (numeric or cellstr). Overlap is
%                     tested only within the same session.
%   winStart        - Window starts (s)
%   winEnd          - Window ends (s)
%   score           - Ranking score per window
%   higherIsBetter  - true: larger score wins; false: smaller score wins
%
% Goal:
%   Rank finite-score windows and keep a window only if it does not overlap
%   an already kept window from the same session.
%
% Returns:
%   keepMask - Logical column, true for kept windows

if nargin < 5 || isempty(higherIsBetter)
  higherIsBetter = true;
end

winStart = winStart(:);
winEnd = winEnd(:);
score = score(:);
nWin = numel(winStart);
keepMask = false(nWin, 1);
if nWin < 1
  return;
end
if numel(winEnd) ~= nWin || numel(score) ~= nWin
  error('select_nonoverlapping_windows:SizeMismatch', ...
    'sessionKey, winStart, winEnd, and score must have the same length.');
end

sessionKey = normalize_session_key(sessionKey, nWin);
finiteScore = isfinite(score) & isfinite(winStart) & isfinite(winEnd) & (winEnd > winStart);
candIdx = find(finiteScore);
if isempty(candIdx)
  return;
end

if higherIsBetter
  [~, order] = sort(score(candIdx), 'descend');
else
  [~, order] = sort(score(candIdx), 'ascend');
end
candIdx = candIdx(order);

keptIdx = zeros(0, 1);
for iCand = 1:numel(candIdx)
  thisIdx = candIdx(iCand);
  if overlaps_kept(thisIdx, keptIdx, sessionKey, winStart, winEnd)
    continue;
  end
  keepMask(thisIdx) = true;
  keptIdx(end + 1, 1) = thisIdx; %#ok<AGROW>
end
end

function sessionKey = normalize_session_key(sessionKey, nWin)
% NORMALIZE_SESSION_KEY - Numeric session ids for overlap tests

if isnumeric(sessionKey) || islogical(sessionKey)
  sessionKey = double(sessionKey(:));
elseif isstring(sessionKey)
  sessionKey = cellstr(sessionKey);
elseif ischar(sessionKey)
  sessionKey = cellstr(sessionKey);
end
if iscell(sessionKey)
  sessionKey = sessionKey(:);
  [~, ~, sessionKey] = unique(sessionKey, 'stable');
  sessionKey = double(sessionKey);
end
if numel(sessionKey) ~= nWin
  error('select_nonoverlapping_windows:BadSessionKey', ...
    'sessionKey must have one entry per window.');
end
end

function tf = overlaps_kept(thisIdx, keptIdx, sessionKey, winStart, winEnd)
% OVERLAPS_KEPT - True if this window overlaps a kept window in the same session

tf = false;
if isempty(keptIdx)
  return;
end
sameSession = sessionKey(keptIdx) == sessionKey(thisIdx);
if ~any(sameSession)
  return;
end
keptSame = keptIdx(sameSession);
tf = any(winStart(thisIdx) < winEnd(keptSame) & winEnd(thisIdx) > winStart(keptSame));
end
