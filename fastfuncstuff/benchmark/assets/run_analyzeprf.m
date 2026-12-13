function run_analyzeprf(infile, outfile, nworkers)
% analyzePRF on the voxels the pyrf bench check exported, timing the fit.
%
% infile holds `stimulus` (runs x 1 cell, row x col x time each), `data` (runs x 1 cell
% of voxels x time, single), `tr` and `maxpolydeg`. Settings are analyzePRF's
% recommended ones (seedmode 2: supergrid seeds) with its default model (CSS, staged
% exponent) and canonical HRF: what ffs_pyrf -hrf canonical reproduces.
% Same driver as scripts/prf_validation/run_analyzeprf.m, with one aperture per run.

% analyzePRF bundles utilities that knkutils also ships; whichever is added last wins,
% so add analyzePRF last and check it stuck (wiki: analyzePRF MATLAB path shadowing).
apdir = getenv('ANALYZEPRF_DIR');
if isempty(apdir)
  apdir = fullfile(getenv('HOME'), 'Dropbox', 'Resources', 'code', 'matlab_toolboxes', 'analyzePRF');
end
assert(isfile(fullfile(apdir, 'analyzePRF.m')), ...
       'Set ANALYZEPRF_DIR to the folder containing analyzePRF.m (tried %s)', apdir);
addpath(genpath(apdir));
% MATLAB resolves symlinks in which() (e.g. ~/Dropbox -> Library/CloudStorage/Dropbox).
posrect_path = which('posrect');
assert(~isempty(posrect_path) && ...
       strcmp(char(java.io.File(posrect_path).getCanonicalPath()), ...
              char(java.io.File(fullfile(apdir, 'utilities', 'posrect.m')).getCanonicalPath())), ...
       'posrect shadowed: %s', posrect_path);
in = load(infile);
nruns = numel(in.data);
stim = cellfun(@double, in.stimulus(:)', 'UniformOutput', false);
data = cellfun(@double, in.data(:)', 'UniformOutput', false);

pool = gcp('nocreate');
if isempty(pool) || pool.NumWorkers ~= nworkers
  delete(pool);
  parpool('local', nworkers);
end

opts = struct('seedmode', 2, 'display', 'off', 'maxpolydeg', double(in.maxpolydeg));
t0 = tic;
results = analyzePRF(stim, data, double(in.tr), opts);
elapsed = toc(t0);
fprintf('analyzePRF: %d voxels, %d runs, %.1f s on %d workers\n', ...
        size(data{1}, 1), nruns, elapsed, nworkers);

% Drop the model-fit time series (huge, and recomputable).
keep = {'ang', 'ecc', 'expt', 'rfsize', 'R2', 'gain', 'resnorms', 'numiters'};
out = struct();
for k = 1:numel(keep)
  if isfield(results, keep{k})
    out.(keep{k}) = results.(keep{k});
  end
end
out.params = results.params;
out.hrf = getcanonicalhrf(double(in.tr), double(in.tr))';  % what analyzePRF used
out.elapsed = elapsed;
out.nworkers = nworkers;
save(outfile, '-struct', 'out', '-v7');
end
