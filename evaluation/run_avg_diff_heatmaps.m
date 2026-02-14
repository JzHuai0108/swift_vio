% run_avg_diff_heatmaps.m
% Compose all requested comparisons and produce:
%  - avg diff heatmap (with colorbar) for each folder/prefix pair
%  - histogram for each avg diff matrix
%  - saved figures (PDF + PNG) in each folder (or a central output dir)
%
% Diff definition:
%   if abs(r) > eps_ref:  d = abs((r - e) ./ r)
%   else:                 d = abs(r - e)
%
% Mat sizes:
%   Jz_*:     9x6   (rows: ΔR, Δp, Δv; cols: b_a, b_g)
%   Sigma_z:  15x15 (rows/cols: δφ_se, δp_se, δv_se, δb_a, δb_g)
%   cov/transition: 15x15 (rows/cols: δp_se, δφ_se, δv_se, δb_g, δb_a)

clear; clc;

% --------------------------- Global config ---------------------------
idx0 = 0; idx1 = 99;
eps_ref = 1e-3;

use_log10 = false;      % visualize log10(avgD + eps) for dynamic range
save_pdf = true;       % best for publication
save_png = true;       % good for slides/quick view
png_dpi  = 600;

colormapName = "parula";

% Where to save figures:
%   "in_folder" => save into each folder
%   or set a central folder path, e.g. "/tmp/avgdiff_out"
save_mode = "central_out";
central_out = "./avgdiff_out";
root_folder = "/media/jhuai/docker/vision/swift_vio_ws"; 
% -------------------------------------------------------------------
jobs = {
    struct("folder", fullfile(root_folder,"preint_by_prop_tangent"), ...
           "A","Jz_ba_bg_gtsam","B","Jz_ba_bg_rk4", ...
           "type","JZ", ...
           "tag","preint_by_prop_tangent_Jz")

    struct("folder", fullfile(root_folder,"preint_by_prop_manifold"), ...
           "A","Jz_ba_bg_gtsam","B","Jz_ba_bg_rk4", ...
           "type","JZ", ...
           "tag","preint_by_prop_manifold_Jz")

    struct("folder", fullfile(root_folder,"preint_by_prop_tangent"), ...
           "A","Sigma_z_gtsam","B","Sigma_z_rk4", ...
           "type","SIGMAZ", ...
           "tag","preint_by_prop_tangent_Sigma_z")

    struct("folder", fullfile(root_folder,"preint_by_prop_manifold"), ...
           "A","Sigma_z_gtsam","B","Sigma_z_rk4", ...
           "type","SIGMAZ", ...
           "tag","preint_by_prop_manifold_Sigma_z")

    struct("folder", fullfile(root_folder,"prop_by_preint_tangent"), ...
           "A","cov_rk4","B","cov_gtsam", ...
           "type","COVTRANS", ...
           "tag","prop_by_preint_tangent_cov")

    struct("folder", fullfile(root_folder,"prop_by_preint_manifold"), ...
           "A","cov_rk4","B","cov_gtsam", ...
           "type","COVTRANS", ...
           "tag","prop_by_preint_manifold_cov")

    struct("folder", fullfile(root_folder,"prop_by_preint_tangent"), ...
           "A","transition_rk4","B","transition_gtsam", ...
           "type","COVTRANS", ...
           "tag","prop_by_preint_tangent_transition")

    struct("folder", fullfile(root_folder,"prop_by_preint_manifold"), ...
           "A","transition_rk4","B","transition_gtsam", ...
           "type","COVTRANS", ...
           "tag","prop_by_preint_manifold_transition")
};

if save_mode ~= "in_folder"
    if ~exist(central_out, "dir"), mkdir(central_out); end
end


% summary across jobs
Summary = struct([]);
for j = 1:numel(jobs)
    job = jobs{j};
    fprintf("\n=== JOB %d/%d: %s | %s vs %s ===\n", j, numel(jobs), job.folder, job.A, job.B);

    % Decide output folder
    if save_mode == "in_folder"
        outDir = string(job.folder);
    else
        outDir = string(central_out);
    end
    if ~exist(outDir, "dir"), mkdir(outDir); end

    [avgD, S] = avg_diff_heatmap(job.folder, job.A, job.B, ...
        "idx0", idx0, "idx1", idx1, ...
        "eps_ref", eps_ref, ...
        "use_log10", use_log10, ...
        "colormapName", colormapName, ...
        "matrixType", job.type, ...
        "figTitle", job.tag);

    % Save figures
    if save_pdf
        exportgraphics(S.fig_heatmap, fullfile(outDir, job.tag + "_heatmap.pdf"), ...
            "ContentType","vector","BackgroundColor","white");
        exportgraphics(S.fig_hist, fullfile(outDir, job.tag + "_hist.pdf"), ...
            "ContentType","vector","BackgroundColor","white");
    end
    if save_png
        exportgraphics(S.fig_heatmap, fullfile(outDir, job.tag + "_heatmap.png"), ...
            "Resolution", png_dpi, "BackgroundColor","white");
        exportgraphics(S.fig_hist, fullfile(outDir, job.tag + "_hist.png"), ...
            "Resolution", png_dpi, "BackgroundColor","white");
    end

    % Print a short summary
    fprintf("Loaded %d/%d valid pairs.\n", S.validCount, S.totalPairs);
    fprintf("avgD stats: mean=%.3g, median=%.3g, p90=%.3g, p99=%.3g, max=%.3g\n", ...
        S.avg_mean, S.avg_median, S.avg_p90, S.avg_p99, S.avg_max);
    fprintf("Worst pair by max(d): k=%d, max=%.3g, mean=%.3g\n", ...
        S.worstK, S.worstPairMax, S.worstPairMean);

    % store summary
    Summary(j).tag = job.tag;
    Summary(j).folder = job.folder;
    Summary(j).A = job.A;
    Summary(j).B = job.B;
    Summary(j).type = job.type;
    Summary(j).validCount = S.validCount;
    Summary(j).avg_mean = S.avg_mean;
    Summary(j).avg_p99 = S.avg_p99;
    Summary(j).avg_max = S.avg_max;
    Summary(j).worstK = S.worstK;
    Summary(j).worstPairMax = S.worstPairMax;
end

% Optional: write job summary table
T = struct2table(Summary);
disp(T);
if save_mode == "in_folder"
    % write a copy to current folder
    writetable(T, "avgdiff_jobs_summary.csv");
else
    writetable(T, fullfile(central_out, "avgdiff_jobs_summary.csv"));
end

% =========================== Local functions ===========================

function [avgD, S] = avg_diff_heatmap(folder, A_prefix, B_prefix, varargin)
%AVG_DIFF_HEATMAP Read A/B matrices (0..99), compute per-entry diff, average, and visualize.
%
% Required:
%   folder, A_prefix, B_prefix
%
% Name-value args:
%   "idx0","idx1","eps_ref","use_log10","colormapName","matrixType","figTitle"

    p = inputParser;
    p.addRequired("folder", @(x) ischar(x) || isstring(x));
    p.addRequired("A_prefix", @(x) ischar(x) || isstring(x));
    p.addRequired("B_prefix", @(x) ischar(x) || isstring(x));
    p.addParameter("idx0", 0, @(x) isnumeric(x) && isscalar(x));
    p.addParameter("idx1", 99, @(x) isnumeric(x) && isscalar(x));
    p.addParameter("eps_ref", 1e-3, @(x) isnumeric(x) && isscalar(x) && x>0);
    p.addParameter("use_log10", true, @(x) islogical(x) && isscalar(x));
    p.addParameter("colormapName", "parula", @(x) ischar(x) || isstring(x));
    p.addParameter("matrixType", "AUTO", @(x) ischar(x) || isstring(x));
    p.addParameter("figTitle", "avg_diff", @(x) ischar(x) || isstring(x));
    p.parse(folder, A_prefix, B_prefix, varargin{:});

    folder = string(p.Results.folder);
    A_prefix = string(p.Results.A_prefix);
    B_prefix = string(p.Results.B_prefix);

    if ~endsWith(A_prefix, "_"), A_prefix = A_prefix + "_"; end
    if ~endsWith(B_prefix, "_"), B_prefix = B_prefix + "_"; end

    idx0 = p.Results.idx0; idx1 = p.Results.idx1;
    eps_ref = p.Results.eps_ref;
    use_log10 = p.Results.use_log10;
    cmap = string(p.Results.colormapName);
    matrixType = upper(string(p.Results.matrixType));
    figTitle = string(p.Results.figTitle);

    nPairs = idx1 - idx0 + 1;

    acc = [];
    validCount = 0;
    pairMax = nan(nPairs,1);
    pairMean = nan(nPairs,1);
    ok = false(nPairs,1);

    for k = idx0:idx1
        ii = k - idx0 + 1;

        fa = fullfile(folder, sprintf("%s%d.txt", A_prefix, k));
        fb = fullfile(folder, sprintf("%s%d.txt", B_prefix, k));

        if ~isfile(fa) || ~isfile(fb)
            continue;
        end

        A = readmatrix(fa);
        B = readmatrix(fb);
        if ~isequal(size(A), size(B))
            continue;
        end

        if isempty(acc)
            acc = zeros(size(A));
        end

        R = A; E = B;
        mask_rel = abs(R) > eps_ref;
        mask_abs = ~mask_rel;

        d = zeros(size(R));
        d(mask_rel) = abs((R(mask_rel) - E(mask_rel)) ./ R(mask_rel));
        d(mask_abs) = abs(R(mask_abs) - E(mask_abs));

        acc = acc + d;
        validCount = validCount + 1;

        dv = d(:);
        pairMax(ii) = max(dv);
        pairMean(ii) = mean(dv, "omitnan");
        ok(ii) = true;
    end

    if validCount == 0
        error("No valid pairs found in %s for %s / %s", folder, A_prefix, B_prefix);
    end

    avgD = acc / validCount;

    % Worst pair
    [worstPairMax, worstIdxLocal] = max(pairMax);
    worstK = (worstIdxLocal - 1) + idx0;
    worstPairMean = pairMean(worstIdxLocal);

    % avg stats
    av = avgD(:);
    avg_mean = mean(av, "omitnan");
    avg_median = median(av, "omitnan");
    avg_p90 = prctile(av, 90);
    avg_p99 = prctile(av, 99);
    avg_max = max(av);

    % --------- Heatmap figure ---------
    fig1 = figure("Name", figTitle + "_heatmap");
    if use_log10
        imagesc(log10(avgD + eps));
        % title(figTitle + sprintf(" | log10(avgD+eps) | %d pairs", validCount), "Interpreter","none");
    else
        imagesc(avgD);
        % title(figTitle + sprintf(" | avgD | %d pairs", validCount), "Interpreter","none");
    end
    axis image;
    colormap(cmap);
    colorbar;
    set(gca, "FontSize", 12);

    % Apply block labels if known type (sizes assumed fixed as you stated)
    if matrixType == "AUTO"
        sz = size(avgD);
        if isequal(sz, [9 6])
            matrixType = "JZ";
        elseif isequal(sz, [15 15])
            % default to SIGMAZ labeling unless user specifies COVTRANS
            matrixType = "SIGMAZ";
        end
    end
    applyLabelsByType(matrixType);

    % --------- Histogram figure ---------
    fig2 = figure("Name", figTitle + "_hist");
    histogram(avgD(:), 200);
    set(gca, "XScale", "log");
    grid on;
    title(figTitle + " | histogram(avgD)", "Interpreter","none");
    xlabel("avgD"); ylabel("count");
    set(gca, "FontSize", 12);

    % Output struct
    S = struct();
    S.totalPairs = nPairs;
    S.validCount = validCount;
    S.worstK = worstK;
    S.worstPairMax = worstPairMax;
    S.worstPairMean = worstPairMean;
    S.avg_mean = avg_mean;
    S.avg_median = avg_median;
    S.avg_p90 = avg_p90;
    S.avg_p99 = avg_p99;
    S.avg_max = avg_max;
    S.fig_heatmap = fig1;
    S.fig_hist = fig2;
end

function applyLabelsByType(matrixType)
% Apply your requested block labels to the current axes, based on matrix type.
    ax = gca;

    switch upper(string(matrixType))
        case "JZ"
            % 9x6: rows ΔR Δp Δv ; cols b_a b_g
            rowSizes = [3 3 3];
            colSizes = [3 3];
            rowLabels = {'$\Delta \mathbf{R}$', '$\Delta \mathbf{p}$', '$\Delta \mathbf{v}$'};
            colLabels = {'$\mathbf{b}_a$', '$\mathbf{b}_g$'};
            applyBlockLabels(ax, rowSizes, colSizes, rowLabels, colLabels);

        case "SIGMAZ"
            % 15x15: δφ_se δp_se δv_se δb_a δb_g
            sizes = [3 3 3 3 3];
            labels = { ...
                '$\delta \phi_{se}$', ...
                '$\delta \mathbf{p}_{se}$', ...
                '$\delta \mathbf{v}_{se}$', ...
                '$\delta \mathbf{b}_a$', ...
                '$\delta \mathbf{b}_g$'};
            applyBlockLabels(ax, sizes, sizes, labels, labels);

        case "COVTRANS"
            % 15x15: δp_se δφ_se δv_se δb_g δb_a
            sizes = [3 3 3 3 3];
            labels = { ...
                '$\delta \mathbf{p}_{se}$', ...
                '$\delta \phi_{se}$', ...
                '$\delta \mathbf{v}_{se}$', ...
                '$\delta \mathbf{b}_g$', ...
                '$\delta \mathbf{b}_a$'};
            applyBlockLabels(ax, sizes, sizes, labels, labels);

        otherwise
            % do nothing
    end
end

function applyBlockLabels(ax, rowSizes, colSizes, rowLabels, colLabels)
% Place ticks at block centers and set LaTeX tick labels.
    rowCenters = cumsum(rowSizes) - rowSizes/2 + 0.5;
    colCenters = cumsum(colSizes) - colSizes/2 + 0.5;

    ax.YTick = rowCenters;
    ax.XTick = colCenters;
    ax.YTickLabel = rowLabels;
    ax.XTickLabel = colLabels;
    ax.TickLabelInterpreter = 'latex';

    % improve readability
    xtickangle(ax, 30);
    axis(ax, "image");

    % Optional block boundary lines
    hold(ax, "on");
    for r = cumsum(rowSizes)
        yline(ax, r + 0.5, 'k-', 'LineWidth', 0.5);
    end
    for c = cumsum(colSizes)
        xline(ax, c + 0.5, 'k-', 'LineWidth', 0.5);
    end
    hold(ax, "off");
end