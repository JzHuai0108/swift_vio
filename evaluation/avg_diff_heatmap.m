function avg_diff_heatmap(folder, A_prefix, B_prefix)
close all;
% Validate inputs
if nargin < 3
    error('Usage: avg_diff_heatmap(folder, A_prefix, B_prefix)');
end

% Convert to string for safe concatenation
folder   = string(folder);
A_prefix = string(A_prefix);
B_prefix = string(B_prefix);

% Ensure prefixes end with "_"
if ~endsWith(A_prefix, "_")
    A_prefix = A_prefix + "_";
end

if ~endsWith(B_prefix, "_")
    B_prefix = B_prefix + "_";
end

idx0 = 0;
idx1 = 99;

eps_ref = 1e-3;     % switch between relative/absolute
use_log10 = false;   % visualize log10(avgD + eps) to see dynamic range
colormapName = "parula";
% ---------------------------------------------------

nPairs = idx1 - idx0 + 1;

avgSum = [];             % will be initialized after first valid pair
validCount = 0;

% per-pair stats (optional, helps find outliers)
pairMax = nan(nPairs,1);
pairMean = nan(nPairs,1);
pairOk = false(nPairs,1);

fprintf("Folder: %s\nA: %s%%d.txt\nB: %s%%d.txt\nRange: %d..%d\n\n", ...
    folder, A_prefix, B_prefix, idx0, idx1);

for k = idx0:idx1
    ii = k - idx0 + 1;

    fa = fullfile(folder, sprintf("%s%d.txt", A_prefix, k));
    fb = fullfile(folder, sprintf("%s%d.txt", B_prefix, k));

    if ~isfile(fa)
        warning("Missing A file: %s (skip %d)", fa, k);
        continue;
    end
    if ~isfile(fb)
        warning("Missing B file: %s (skip %d)", fb, k);
        continue;
    end

    A = readmatrix(fa);
    B = readmatrix(fb);

    if ~isequal(size(A), size(B))
        warning("Size mismatch at %d: A=%s, B=%s (skip)", ...
            k, mat2str(size(A)), mat2str(size(B)));
        continue;
    end

    % init accumulator size from first valid pair
    if isempty(avgSum)
        avgSum = zeros(size(A));
    end

    % compute diff matrix d
    R = A; E = B;
    mask_rel = abs(R) > eps_ref;
    mask_abs = ~mask_rel;

    d = zeros(size(R));
    d(mask_rel) = abs((R(mask_rel) - E(mask_rel)) ./ R(mask_rel)); % relative
    d(mask_abs) = abs(R(mask_abs) - E(mask_abs));                  % absolute

    avgSum = avgSum + d;
    validCount = validCount + 1;

    dv = d(:);
    pairMax(ii) = max(dv);
    pairMean(ii) = mean(dv, "omitnan");
    pairOk(ii) = true;
end

if validCount == 0
    error("No valid pairs loaded. Check folder/prefix/range.");
end

avgD = avgSum / validCount;

fprintf("\nLoaded %d/%d valid pairs.\n", validCount, nPairs);

% Identify worst pair by max diff (among valid)
[worstMax, worstIdxLocal] = max(pairMax);
worstK = (worstIdxLocal - 1) + idx0;
fprintf("Worst pair (by max(d)): k=%d, max(d)=%.3g, mean(d)=%.3g\n", ...
    worstK, worstMax, pairMean(worstIdxLocal));

% Global summary of avgD
av = avgD(:);
fprintf("AvgD stats: mean=%.3g, median=%.3g, p90=%.3g, p99=%.3g, max=%.3g\n", ...
    mean(av,"omitnan"), median(av,"omitnan"), prctile(av,90), prctile(av,99), max(av));

% ------------------- VISUALIZATION -------------------
figure("Name","Average diff matrix");

if use_log10
    imagesc(log10(avgD + eps));  % eps prevents log(0)
    % title(sprintf("Average diff (log10(avgD+eps)), %d pairs", validCount), "Interpreter","none");
else
    imagesc(avgD);
    % title(sprintf("Average diff (avgD), %d pairs", validCount), "Interpreter","none");
end

axis image;
% xlabel("col"); ylabel("row");
colormap(colormapName);
colorbar;
outName = fullfile(folder, A_prefix + "avg_diff");
exportgraphics(gcf, outName + ".pdf", ...
    "ContentType", "vector", ...
    "BackgroundColor", "white");
exportgraphics(gcf, outName + ".png", ...
    "Resolution", 600, ...
    "BackgroundColor", "white");

% Optional: also show distribution of avgD
figure("Name","Average diff histogram");
histogram(avgD(:), 200);
set(gca, "XScale", "log");
grid on;
% title("Histogram of avgD entries (x in log scale)", "Interpreter","none");
xlabel("avgD"); ylabel("count");

outName = fullfile(folder, A_prefix + "avg_diff_hist");
exportgraphics(gcf, outName + ".pdf", ...
    "ContentType", "vector", ...
    "BackgroundColor", "white");
exportgraphics(gcf, outName + ".png", ...
    "Resolution", 600, ...
    "BackgroundColor", "white");
