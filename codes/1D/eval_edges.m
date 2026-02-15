function eval_edges()
clc; close all;

root = '/MATLAB Drive/EE569_HW2';

disp("ROOT = " + root);
disp(fullfile(root,'content','Bird_GT.mat'));
assert(isfile(fullfile(root,'content','Bird_GT.mat')), "Bird_GT.mat not found. Check root path.");

outDir = fullfile(root,'outputs','1D');
if ~exist(outDir,'dir'), mkdir(outDir); end

% Load GTs
bird = load(fullfile(root,'content','Bird_GT.mat'));
deer = load(fullfile(root,'content','Deer_GT.mat'));

% Evaluate each set
eval_set('Bird', bird.groundTruth, fullfile(root,'outputs','1A'), 'Bird_Edge_*.png', outDir);
eval_set('Bird', bird.groundTruth, fullfile(root,'outputs','1B'), 'Bird_Canny_*.png', outDir);
eval_set('Bird', bird.groundTruth, fullfile(root,'outputs','1C'), 'Bird_SE_bin_*.png', outDir);

eval_set('Deer', deer.groundTruth, fullfile(root,'outputs','1A'), 'Deer_Edge_*.png', outDir);
eval_set('Deer', deer.groundTruth, fullfile(root,'outputs','1B'), 'Deer_Canny_*.png', outDir);
eval_set('Deer', deer.groundTruth, fullfile(root,'outputs','1C'), 'Deer_SE_bin_*.png', outDir);
end

function eval_set(imgName, GTcell, folder, pattern, outDir)
files = dir(fullfile(folder, pattern));
if isempty(files)
    fprintf('No files found: %s/%s\n', folder, pattern);
    return;
end

% Pre-extract GT boundary maps
G = cell(1, numel(GTcell));
for i = 1:numel(GTcell)
    G{i} = logical(GTcell{i}.Boundaries);
end

% Store results for plotting
xvals = nan(numel(files),1);
Fvals = nan(numel(files),1);

for k = 1:numel(files)
    fpath = fullfile(files(k).folder, files(k).name);
    E = read_edge_png_as_logical(fpath);

    % compute P/R per GT
    P = zeros(numel(G),1);
    R = zeros(numel(G),1);

    for i = 1:numel(G)
        [P(i), R(i)] = precision_recall(E, G{i});
    end

    meanP = mean(P);
    meanR = mean(R);
    F = f_measure(meanP, meanR);

    % save table
    T = table((1:numel(G))', P, R, 'VariableNames', {'GT','Precision','Recall'});
    summary = table(meanP, meanR, F, 'VariableNames', {'MeanPrecision','MeanRecall','Fmeasure'});

    base = erase(files(k).name, '.png');
    writetable(T, fullfile(outDir, sprintf('%s_%s_PR_byGT.csv', imgName, base)));
    writetable(summary, fullfile(outDir, sprintf('%s_%s_summary.csv', imgName, base)));

    % parse threshold for plotting (best-effort)
    xvals(k) = parse_threshold_from_name(files(k).name);
    Fvals(k) = F;

    fprintf('%s | %s | meanP=%.4f meanR=%.4f F=%.4f\n', imgName, files(k).name, meanP, meanR, F);
end

% Plot F vs threshold (only if thresholds parsed)
valid = ~isnan(xvals);
if nnz(valid) >= 2
    [xs, idx] = sort(xvals(valid));
    Fs = Fvals(valid);
    Fs = Fs(idx);

    fig = figure('Visible','off');
    plot(xs, Fs, 'o-'); grid on;
    xlabel('Threshold'); ylabel('F-measure');
    title(sprintf('%s: F-measure vs Threshold (%s)', imgName, pattern));
    
    outPdf = fullfile(outDir, sprintf('%s_%s_Fcurve.pdf', imgName, sanitize(pattern)));

    try
        exportgraphics(fig, outPdf, 'ContentType','vector'); % PDF, very reliable on MATLAB Drive
    catch ME
        warning('Plot save failed for %s (%s). Continuing without plot.', outPdf, ME.message);
    end
    close(fig);



    % best
    [bestF, bi] = max(Fs);
    bestT = xs(bi);
    fid = fopen(fullfile(outDir, sprintf('%s_%s_best.txt', imgName, sanitize(pattern))), 'w');
    fprintf(fid, 'Best F = %.6f at threshold = %.6f\n', bestF, bestT);
    fclose(fid);
end
end

function E = read_edge_png_as_logical(fpath)
I = imread(fpath);
if ndims(I) == 3
    I = rgb2gray(I);
end

% Normalize to [0,1] for safety
I = double(I);
if max(I(:)) > 1, I = I / 255.0; end

% Convert to binary: anything not "background" is edge.
% If your maps are already binary, this will behave.
BW = I < 0.5; % assume dark edges initially

% Auto-fix polarity: edges should be minority
if nnz(BW) > numel(BW)/2
    BW = ~BW;
end

E = logical(BW);
end

function [P, R] = precision_recall(E, G)
% E and G are logical same size
if ~isequal(size(E), size(G))
    error('Size mismatch: E is %dx%d, G is %dx%d', size(E,1), size(E,2), size(G,1), size(G,2));
end

TP = nnz(E & G);
FP = nnz(E & ~G);
FN = nnz(~E & G);

if (TP + FP) == 0, P = 0; else, P = TP / (TP + FP); end
if (TP + FN) == 0, R = 0; else, R = TP / (TP + FN); end
end

function F = f_measure(P, R)
if (P + R) == 0, F = 0; else, F = 2*P*R/(P+R); end
end

function t = parse_threshold_from_name(name)
% best-effort parsing for your three styles:
% Bird_Edge_10pct.png -> 0.10
% Bird_SE_bin_T0.050.png -> 0.050
% Bird_Canny_L0.05_H0.15.png -> use H (0.15)

t = nan;

m = regexp(name, '_([0-9]+)pct', 'tokens', 'once');
if ~isempty(m)
    t = str2double(m{1})/100;
    return;
end

m = regexp(name, '_T([0-9]*\.[0-9]+)', 'tokens', 'once');
if ~isempty(m)
    t = str2double(m{1});
    return;
end

m = regexp(name, '_H([0-9]*\.[0-9]+)', 'tokens', 'once');
if ~isempty(m)
    t = str2double(m{1});
    return;
end
end

function s = sanitize(pattern)
s = regexprep(pattern, '[^a-zA-Z0-9]+', '_');
end
