function [clusterIds, prototypes, clusterSizes] = cluster_bout_occupancy_windows( ...
    occupancy, clusterJsCutoff)
% CLUSTER_BOUT_OCCUPANCY_WINDOWS - Hierarchical JS clusters of occupancy rows
%
% Variables:
%   occupancy       - [nWin x nLabel] occupancy or probability rows
%   clusterJsCutoff - Merge cutoff on Jensen-Shannon divergence (bits)
%
% Goal:
%   Cluster window occupancy vectors with average-linkage hierarchical
%   clustering on Jensen-Shannon divergence. Large sets are clustered on
%   unique occupancy rows rounded to 0.001, then mapped back so cluster
%   size counts original windows.
%
% Returns:
%   clusterIds   - Cluster index per window (1..nCluster)
%   prototypes   - [nCluster x nLabel] medoid occupancy of each cluster
%   clusterSizes - Window count per cluster

occupancy = double(occupancy);
clusterIds = zeros(0, 1);
prototypes = zeros(0, size(occupancy, 2));
clusterSizes = zeros(0, 1);
if isempty(occupancy)
  return;
end
if ~(isscalar(clusterJsCutoff) && isfinite(clusterJsCutoff) && clusterJsCutoff >= 0)
  error('cluster_bout_occupancy_windows:BadCutoff', ...
    'clusterJsCutoff must be a nonnegative scalar.');
end

nWin = size(occupancy, 1);
nLabel = size(occupancy, 2);
roundScale = 1000;
maxUniqueRows = 6000;

roundedOcc = round(occupancy * roundScale) / roundScale;
[uniqueOcc, ~, uniqueIdx] = unique(roundedOcc, 'rows', 'stable');
if size(uniqueOcc, 1) > maxUniqueRows
  roundScale = 100;
  roundedOcc = round(occupancy * roundScale) / roundScale;
  [uniqueOcc, ~, uniqueIdx] = unique(roundedOcc, 'rows', 'stable');
  fprintf(['cluster_bout_occupancy_windows: coarsened occupancy rounding ', ...
    'to 0.01 because unique rows exceeded %d.\n'], maxUniqueRows);
end
if size(uniqueOcc, 1) == 1
  clusterIds = ones(nWin, 1);
else
  uniqueCluster = cluster_rows(uniqueOcc, clusterJsCutoff);
  clusterIds = uniqueCluster(uniqueIdx);
end

nCluster = max(clusterIds);
prototypes = zeros(nCluster, nLabel);
clusterSizes = zeros(nCluster, 1);
for iCluster = 1:nCluster
  memberIdx = find(clusterIds == iCluster);
  clusterSizes(iCluster) = numel(memberIdx);
  prototypes(iCluster, :) = cluster_medoid(occupancy(memberIdx, :));
end
end

function clusterIds = cluster_rows(occupancy, clusterJsCutoff)
% CLUSTER_ROWS - Average-linkage clusters of occupancy rows

nWin = size(occupancy, 1);
if nWin == 1
  clusterIds = 1;
  return;
end

distMat = pairwise_js_matrix(occupancy);
linkTree = linkage(squareform(distMat), 'average');
clusterIds = cluster(linkTree, 'cutoff', clusterJsCutoff, 'criterion', 'distance');
clusterIds = clusterIds(:);
end

function distMat = pairwise_js_matrix(occupancy)
% PAIRWISE_JS_MATRIX - Symmetric JS divergence matrix

nWin = size(occupancy, 1);
distMat = zeros(nWin, nWin);
for iWin = 1:(nWin - 1)
  jsVals = jensen_shannon_divergence(occupancy((iWin + 1):nWin, :), occupancy(iWin, :));
  distMat(iWin, (iWin + 1):nWin) = jsVals(:)';
  distMat((iWin + 1):nWin, iWin) = jsVals(:);
end
end

function medoidOcc = cluster_medoid(occupancy)
% CLUSTER_MEDOID - Member row with smallest total JS distance to the others

nMember = size(occupancy, 1);
if nMember == 1
  medoidOcc = occupancy(1, :);
  return;
end

maxMedoidCandidates = 400;
if nMember > maxMedoidCandidates
  roundedOcc = round(occupancy * 1000) / 1000;
  [candOcc, ~, ~] = unique(roundedOcc, 'rows', 'stable');
else
  candOcc = occupancy;
end

nCand = size(candOcc, 1);
totalDist = inf(nCand, 1);
for iCand = 1:nCand
  jsVals = jensen_shannon_divergence(occupancy, candOcc(iCand, :));
  totalDist(iCand) = sum(jsVals(isfinite(jsVals)));
end
[~, bestIdx] = min(totalDist);
medoidOcc = candOcc(bestIdx, :);
end
