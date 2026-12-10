function fsSpike = read_spike_sampling_rate(sessionFolder)
% READ_SPIKE_SAMPLING_RATE - Spike sample rate from the session params.py
%
% Variables:
%   sessionFolder - Session directory that contains spike_times.npy
%
% Goal:
%   np_clock_freq in the alignment equation is this sampling rate. Read
%   sample_rate from the kilosort/phy params.py that sits with the spike
%   file. Do not hardcode 30 kHz; the value is almost always 30000, but it
%   comes from the file.
%
% Returns:
%   fsSpike - Sampling rate in Hz (samples per second)

if nargin < 1 || isempty(sessionFolder)
  error('read_spike_sampling_rate:MissingFolder', 'sessionFolder is required.');
end

paramsPath = fullfile(sessionFolder, 'params.py');
if ~isfile(paramsPath)
  error('read_spike_sampling_rate:NoParams', ...
    ['params.py was not found in %s. sample_rate there is np_clock_freq ', ...
     'for spike_times.npy.'], sessionFolder);
end

paramsText = fileread(paramsPath);
tok = regexp(paramsText, ...
  '(?m)^\s*sample_rate\s*=\s*([0-9]*\.?[0-9]+(?:[eE][+-]?\d+)?)', ...
  'tokens', 'once');
if isempty(tok)
  error('read_spike_sampling_rate:NoSampleRate', ...
    'sample_rate was not found in %s', paramsPath);
end

fsSpike = str2double(tok{1});
if ~isfinite(fsSpike) || fsSpike <= 0
  error('read_spike_sampling_rate:BadSampleRate', ...
    'sample_rate in %s is not a positive number.', paramsPath);
end
end
