# Context: d2 vs bout-label distribution windows

Read this file before changing `criticality_d2_bout_distributions.m` or adding
new distribution probes. Another Cursor session will not have the chat that
created this pipeline.

## Goal

For one `subjectName`, find time windows whose bout-label distributions match
each probe type, compute d2 on those windows, and compare
`interval_timing_task` vs `spontaneous`.

This is a d2-only pipeline. Avalanches, PRG, and engagement splits are out of
scope unless the user asks for them.

Template for loading, paths, d2 settings, and awake filtering:
`src/criticality_manuscript/criticality_spontaneous_vs_task.m`.

## How to run

1. Open `src/criticality_manuscript/criticality_d2_bout_distributions.m`.
2. Set `subjectName` to a subject that appears in both
   `src/interval_timing_task/interval_session_list.m` and
   `src/spontaneous/spontaneous_session_list.m` (current default: `ey9387`).
3. Review the user-set thresholds: `entropyMin`, `clusterJsCutoff`,
   `matchJsCutoff`.
4. Run the script in MATLAB.

Sessions without a bout table are skipped. Interval sessions come from
`interval_session_list`; spontaneous sessions come from
`spontaneous_session_list`. Both lists are filtered by `subjectName`.

Outputs, when `saveResults` is true, go to
`dropPath/criticality_manuscript` (`get_paths().dropPath`):

- `bout_d2_<subject>_w<window>_d2<method>[_<klFit>].mat`
- one PNG per probe with the same file tag

## Files

Runner:

- `src/criticality_manuscript/criticality_d2_bout_distributions.m`

Label map and colors:

- `src/bout_label_id_map.m`
- `src/colors_for_bout_labels.m` (accepts names or integer ids)

Window helpers:

- `src/criticality_manuscript/window_bout_occupancy.m`
- `src/criticality_manuscript/tile_nonoverlapping_windows.m`
- `src/criticality_manuscript/select_nonoverlapping_windows.m`
- `src/criticality_manuscript/jensen_shannon_divergence.m`
- `src/criticality_manuscript/cluster_bout_occupancy_windows.m`
- `src/criticality_manuscript/match_nearest_bout_windows.m`

Shared load / d2 / awake code already in the repo:

- `load_session_data`, `build_session_load_args`
- `apply_manuscript_brain_area_selection`
- `criticality_ar_analysis` with `config.windowCenterTimes`
- `resolve_spontaneous_awake_segments`

Do not use first-appearance bout ids from `load_data` /
`save_session_for_eric.m`. Those ids change by session.

## Bout label key

Current `bouts.csv` names map to fixed integers:

| id | name |
|----|------|
| 1 | inactive |
| 2 | face/head/paw groom |
| 3 | itch |
| 4 | body groom |
| 5 | locomotion |
| 6 | rear |
| 7 | right turn |
| 8 | left turn |
| 9 | eating |

Unknown names map to NaN / unlabeled and do not count toward occupancy.

The user originally wrote type 1 as “grooming (labels 2, 3, and/or 4)”.
After seeing this key, they confirmed type 1 is grooming only: labels **2
and 4**. Label 3 is itch and is not part of type 1.

## Window search

Defaults:

- `windowSize = 30` s (also the d2 window length)
- `tileStep = 1` s
- `minLabelCoverage = 0.95`
- `collectStart = 0`, `collectEnd = []` (full session)
- `brainArea = 'M23M56'`
- `restrictToAwake = true` for spontaneous sessions that have `lfp.mat`

Tiling:

- For offset `0, tileStep, ..., windowSize-tileStep`, start at
  `collectStart + offset` and tile non-overlapping windows of length
  `windowSize`.
- Drop a leftover tail shorter than `windowSize`.
- Windows from different sweeps may overlap. After scoring, keep a greedy
  non-overlapping subset.

Occupancy:

- Fraction of **window duration** spent in each of labels 1–9.
- Coverage is the sum of those fractions.
- Shannon entropy uses log2 after renormalizing labeled occupancy to sum
  to 1.

Spontaneous windows must lie fully inside one awake epoch from
`resolve_spontaneous_awake_segments` when LFP exists. Sessions without
`lfp.mat` use the whole recording. Interval windows use the full collect
range. Engagement splits are not applied.

Non-overlap:

- Within one probe and one context (interval or spontaneous), kept windows
  must not overlap, including across sessions of that context. Overlap is
  tested within a session; different sessions cannot overlap in time.
- Windows from different probes may overlap.
- Greedy rule: rank by the probe score, keep a window only if it does not
  overlap an already kept window of that probe and context.

## Probe types implemented now

Types 1–3 search interval and spontaneous **independently**.

1. Grooming: occupancy of labels 2+4 `> groomMinFrac` (default 0.70).
   Score = that fraction. Higher is better.
2. Inactive: occupancy of label 1 `> inactiveMinFrac` (default 0.70).
   Score = that fraction. Higher is better.
3. High entropy: Shannon entropy `> entropyMin`. Score = entropy. Higher
   is better.

Types 4–5 search **interval first**, then match spontaneous.

1. Multi-sweep tile all interval sessions and collect occupancy vectors.
2. Hierarchical average-linkage clustering with Jensen-Shannon divergence
   (log2). Cut at `clusterJsCutoff`.
3. The two largest clusters are types 4 and 5 (`common1`, `common2`).
   Prototype = cluster medoid.
4. Candidate interval windows are cluster members. Greedy keep by smallest
   JS distance to the medoid.
5. Multi-sweep tile all spontaneous sessions. For each kept interval
   window, take the nearest unused spontaneous window with JS
   `<= matchJsCutoff`.
6. Assign matches greedily by increasing JS. Spontaneous matches of one
   type must be non-overlapping. If no spontaneous window is within cutoff,
   that interval window stays in the interval table with no pair.

If fewer than two interval clusters form, warn and skip the missing type.

## d2 and comparison

After windows are chosen, compute d2 only on those windows:

- `criticality_ar_analysis`
- `config.windowCenterTimes` = kept window centers
- `slidingWindowSize = windowSize`
- `binSizeD2 = 0.04`
- `d2Method = 'kl'` by default, matching the current template script
- `enablePermutations = false`
- PCA / subsampling flags are in the runner config

When `windowCenterTimes` is set, `criticality_ar_analysis` does **not**
re-apply awake filtering. Spontaneous windows must already be restricted
to awake epochs before d2.

For each probe, compare interval vs spontaneous window d2:

- n, mean, median, SEM
- unpaired rank-sum p-value when both sides have at least 2 finite d2
  values
- figure: d2 strip/box for spontaneous vs interval, plus mean occupancy

## Coding conventions for this repo

- Variables: camelCase
- Functions: snake_case
- Each function needs a header comment with variables, goal, and returns
- Prefer vectorized MATLAB
- Keep the runner readable; put reusable pieces in helper functions

## Current status and how to proceed

Implemented: label map, window helpers, probes 1–5, d2 on kept windows,
summary stats, plots, and `.mat` / PNG save.

Not implemented yet: any distribution types beyond 1–5. The user said they
would describe additional types later. When they do, add them as extra
probes in the same runner. Keep the same tiling, occupancy, awake, and
non-overlap rules unless they specify otherwise.

Do not assume later types. Ask if a new probe’s search rule, score, or
matching rule is unclear.

A smoke test on `ey9387_2026_05_19` loaded aligned bouts and tiled 4836
windows. That interval session had no grooming windows above 70% (max
groom occupancy 0.45). Inactive and high-entropy windows were found. The
full multi-session d2 run was not executed during the initial
implementation.

User-set values that may still need tuning after a real run:

- `entropyMin`
- `clusterJsCutoff`
- `matchJsCutoff`

On that same interval session, `clusterJsCutoff = 0.20` put most windows
into one large cluster. If types 4–5 look too coarse or too fragmented,
adjust the cutoff with the user rather than silently changing the rule.
