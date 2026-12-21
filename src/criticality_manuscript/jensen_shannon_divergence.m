function jsDiv = jensen_shannon_divergence(pDist, qDist)
% JENSEN_SHANNON_DIVERGENCE - Jensen-Shannon divergence with log2
%
% Variables:
%   pDist - Probability vector, or [n x k] matrix of distributions
%   qDist - Probability vector, [n x k] matrix, or a single prototype vector
%           matched against each row of pDist
%
% Goal:
%   Return JS divergence in bits. Rows are renormalized to sum to 1.
%   Zero-mass bins contribute 0. Output is in [0, 1] for proper
%   distributions.
%
% Returns:
%   jsDiv - Scalar if both inputs are vectors; otherwise [n x 1]

pDist = double(pDist);
qDist = double(qDist);
returnScalar = isvector(pDist) && isvector(qDist);

if isvector(pDist)
  pDist = pDist(:)';
end
if isvector(qDist)
  qDist = qDist(:)';
end
if size(pDist, 2) ~= size(qDist, 2)
  error('jensen_shannon_divergence:BadSize', ...
    'pDist and qDist must have the same number of labels.');
end
if size(qDist, 1) == 1 && size(pDist, 1) > 1
  qDist = repmat(qDist, size(pDist, 1), 1);
elseif size(pDist, 1) == 1 && size(qDist, 1) > 1
  pDist = repmat(pDist, size(qDist, 1), 1);
end
if size(pDist, 1) ~= size(qDist, 1)
  error('jensen_shannon_divergence:BadSize', ...
    'pDist and qDist must have the same number of rows, or one input is a prototype.');
end

pDist = normalize_prob_rows(pDist);
qDist = normalize_prob_rows(qDist);
mixDist = 0.5 * (pDist + qDist);
jsDiv = 0.5 * kl_divergence_bits_rows(pDist, mixDist) + ...
  0.5 * kl_divergence_bits_rows(qDist, mixDist);
if returnScalar
  jsDiv = jsDiv(1);
end
end

function prob = normalize_prob_rows(prob)
% NORMALIZE_PROB_ROWS - Nonnegative rows scaled to sum to 1

prob(~isfinite(prob) | prob < 0) = 0;
rowSum = sum(prob, 2);
good = rowSum > 0;
prob(good, :) = prob(good, :) ./ rowSum(good);
prob(~good, :) = nan;
end

function klDiv = kl_divergence_bits_rows(pDist, qDist)
% KL_DIVERGENCE_BITS_ROWS - KL(p || q) in bits for each row; 0 log 0 = 0

nRow = size(pDist, 1);
klDiv = nan(nRow, 1);
qSafe = qDist;
qSafe(~isfinite(qSafe) | qSafe <= 0) = realmin;
pos = pDist > 0;
term = zeros(size(pDist));
term(pos) = pDist(pos) .* log2(pDist(pos) ./ qSafe(pos));
klDiv(:) = sum(term, 2);
bad = any(~isfinite(pDist), 2) | any(~isfinite(qDist), 2);
klDiv(bad) = nan;
end
