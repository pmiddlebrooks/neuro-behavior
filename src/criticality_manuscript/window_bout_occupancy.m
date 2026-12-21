function [occupancy, coverage, entropy, labelIds] = window_bout_occupancy( ...
    dataBhv, winStart, winEnd)
% WINDOW_BOUT_OCCUPANCY - Time-weighted bout occupancy in each window
%
% Variables:
%   dataBhv  - Bout table with StartTime, Dur, and Name
%   winStart - Window starts (s)
%   winEnd   - Window ends (s)
%
% Goal:
%   For each window, compute the fraction of window time in bout labels
%   1-9 from bout_label_id_map. Fractions use window duration as the
%   denominator. Shannon entropy (log2) is taken after renormalizing the
%   labeled occupancy so it sums to 1.
%
% Returns:
%   occupancy - [nWin x 9] label fractions of window duration
%   coverage  - [nWin x 1] sum of occupancy (labeled fraction)
%   entropy   - [nWin x 1] Shannon entropy in bits; NaN if unlabeled
%   labelIds  - Integer id per bout (NaN if unknown)

[~, ~, idKey] = bout_label_id_map();
nLabel = numel(idKey.ids);
winStart = winStart(:);
winEnd = winEnd(:);
nWin = numel(winStart);
occupancy = zeros(nWin, nLabel);
coverage = zeros(nWin, 1);
entropy = nan(nWin, 1);
labelIds = zeros(0, 1);

if nWin < 1
  return;
end
if isempty(dataBhv) || ~istable(dataBhv) || height(dataBhv) < 1
  return;
end

boutStart = dataBhv.StartTime(:);
boutEnd = boutStart + dataBhv.Dur(:);
labelIds = bout_label_id_map(dataBhv.Name);
winDur = winEnd - winStart;

validBout = isfinite(labelIds) & (boutEnd > boutStart);
boutStart = boutStart(validBout);
boutEnd = boutEnd(validBout);
labelIds = labelIds(validBout);

for iWin = 1:nWin
  if ~(winDur(iWin) > 0)
    continue;
  end
  overlap = max(0, min(boutEnd, winEnd(iWin)) - max(boutStart, winStart(iWin)));
  hit = overlap > 0;
  if any(hit)
    occupancy(iWin, :) = accumarray(labelIds(hit), overlap(hit), [nLabel, 1])';
  end
  occupancy(iWin, :) = occupancy(iWin, :) / winDur(iWin);
  coverage(iWin) = sum(occupancy(iWin, :));
  entropy(iWin) = shannon_entropy_bits(occupancy(iWin, :), coverage(iWin));
end
end

function entropyVal = shannon_entropy_bits(occupancyRow, coverageVal)
% SHANNON_ENTROPY_BITS - Entropy of labeled occupancy, renormalized to 1

entropyVal = nan;
if ~(coverageVal > 0)
  return;
end
prob = occupancyRow(:)' / coverageVal;
prob = prob(prob > 0);
if isempty(prob)
  return;
end
entropyVal = -sum(prob .* log2(prob));
end
