function eval_edges()
clc; close all;

root = '/MATLAB Drive/EE569_HW2';

disp("ROOT = " + root);
disp(fullfile(root,'content','Bird_GT.mat'));
assert(isfile(fullfile(root,'content','Bird_GT.mat')), "Bird_GT.mat not found. Check root path.");

outDir = fullfile(root,'outputs','1D');
if exist(outDir,'dir')
    % Optional: clean old 1D outputs for a fresh rerun
    delete(fullfile(outDir,'*.csv'));
    delete(fullfile(outDir,'*.txt'));
    delete(fullfile(outDir,'*.pdf'));
else
    mkdir(outDir);
end

% Load GTs
bird = load(fullfile(root,'content','Bird_GT.mat'));
deer = load(fullfile(root,'content','Deer_GT.mat'));

% Evaluate each set (Bird)
eval_set('Bird', bird.groundTruth, fullfile(root,'outputs','1A'), 'Bird_Edge_*.png', outDir, 'Sobel');
eval_set('Bird', bird.groundTruth, fullfile(root,'outputs','1B'), 'Bird_Canny_*.png', outDir, 'Canny');
eval_set('Bird', bird.groundTruth, fullfile(root,'outputs','1C'), 'Bird_SE_bin_*.png', outDir, 'SE');

% Evaluate each set (Deer)
eval_set('Deer', deer.groundTruth, fullfile(root,'outputs','1A'), 'Deer_Edge_*.png', outDir, 'Sobel');
eval_set('Deer', deer.groundTruth, fullfile(root,'outputs','1B'), 'Deer_Canny_*.png', outDir, 'Canny');
eval_set('Deer', deer.groundTruth, fullfile(root,'outputs','1C'), 'Deer_SE_bin_*.png', outDir, 'SE');

disp("Done. Check: " + outDir);
end

function eval_set(imgName, GTcell, folder, pattern, outDir, detectorName)
files = dir(fullfile(folder, pattern));
if isempty(files)
    fprintf('[%s-%s] No files found: %s/%s\n', imgName, detectorName, folder, pattern);
    return;
end

% Sort files by parsed threshold so tables/plots are ordered nicely
tvals = nan(numel(files),1);
for k = 1:numel(files)
    tvals(k) = parse_threshold_from_name(files(k).name);
end
[~, order] = sort(tvals);
files = files(order);
tvals = tvals(order);

% Pre-extract GT boundary maps (logical)
G = cell(1, numel(GTcell));
for i = 1:numel(GTcell)
    G{i} = logical(GTcell{i}.Boundaries);
end

% Collect per-threshold summary for this detector+image
allThresh = nan(numel(files),1);
allMeanP  = nan(numel(files),1);
allMeanR  = nan(numel(files),1);
allF      = nan(numel(files),1);

for k = 1:numel(files)
    fpath = fullfile(files(k).folder, files(k).name);
    E = read_edge_png_as_logical(fpath);

    % Compute P/R per GT
    P = zeros(numel(G),1);
    R = zeros(numel(G),1);
    for i = 1:numel(G)
        [P(i), R(i)] = precision_recall(E, G{i});
    end

    meanP = mean(P);
    meanR = mean(R);
    F = f_measure(meanP, meanR);

    % Store summary arrays
    allThresh(k) = tvals(k);
    allMeanP(k)  = meanP;
    allMeanR(k)  = meanR;
    allF(k)      = F;

    % Report-friendly combined table:
    % GT rows + one "OverallMean" row + one "FinalF" row
    gtIdx = (1:numel(G))';
    Tgt = table(gtIdx, P, R, 'VariableNames', {'GT','Precision','Recall'});

    % One summary row for overall means (MeanP/MeanR)
    Tmean = table(NaN, meanP, meanR, 'VariableNames', {'GT','Precision','Recall'});
    % One row to record final scalar F (stored in Precision column; Recall left NaN)
    Tf = table(NaN, F, NaN, 'VariableNames', {'GT','Precision','Recall'});

    % Add a label column to make the table self-explanatory
    Label = [repmat("GT", numel(G), 1); "OverallMean(P,R)"; "FinalF(in Precision col)"];
    T = [Tgt; Tmean; Tf];
    T = addvars(T, Label, 'Before', 1);

    % Output filename: clean and consistent
    base = erase(files(k).name, '.png');
    tableName = sprintf('%s_%s_%s_PR_table.csv', imgName, detectorName, base);
    writetable(T, fullfile(outDir, tableName));

    fprintf('%s | %s | %s | meanP=%.4f meanR=%.4f F=%.4f\n', ...
        imgName, detectorName, files(k).name, meanP, meanR, F);
end

% Write one compact summary CSV for this detector+image (all thresholds)
S = table(allThresh, allMeanP, allMeanR, allF, ...
    'VariableNames', {'Threshold','MeanPrecision','MeanRecall','Fmeasure'});

summaryCsv = fullfile(outDir, sprintf('%s_%s_threshold_sweep.csv', imgName, detectorName));
writetable(S, summaryCsv);

% Plot F vs threshold (PDF)
valid = ~isnan(allThresh);
if nnz(valid) >= 2
    xs = allThresh(valid);
    Fs = allF(valid);

    fig = figure('Visible','off');
    plot(xs, Fs, 'o-'); grid on;
    xlabel('Threshold');
    ylabel('F-measure');
    title(sprintf('%s - %s: F-measure vs Threshold', imgName, detectorName));

    outPdf = fullfile(outDir, sprintf('%s_%s_Fcurve.pdf', imgName, detectorName));
    try
        exportgraphics(fig, outPdf, 'ContentType','vector');
    catch ME
        warning('Plot save failed for %s (%s). Continuing without plot.', outPdf, ME.message);
    end
    close(fig);

    % Best threshold + best F
    [bestF, bi] = max(Fs);
    bestT = xs(bi);

    bestTxt = fullfile(outDir, sprintf('%s_%s_best.txt', imgName, detectorName));
    fid = fopen(bestTxt, 'w');
    fprintf(fid, 'Image: %s\nDetector: %s\nBest F = %.6f at Threshold = %.6f\n', imgName, detectorName, bestF, bestT);
    fclose(fid);
end
end

function E = read_edge_png_as_logical(fpath)
I = imread(fpath);
if ndims(I) == 3
    I = rgb2gray(I);
end

I = double(I);
if max(I(:)) > 1
    I = I / 255.0;
end

% Start by assuming dark edges on light background
BW = I < 0.5;

% Auto-fix polarity: edges should usually be fewer than non-edges
if nnz(BW) > numel(BW)/2
    BW = ~BW;
end

E = logical(BW);
end

function [P, R] = precision_recall(E, G)
if ~isequal(size(E), size(G))
    error('Size mismatch: E is %dx%d, G is %dx%d', size(E,1), size(E,2), size(G,1), size(G,2));
end

TP = nnz(E & G);
FP = nnz(E & ~G);
FN = nnz(~E & G);

if (TP + FP) == 0
    P = 0;
else
    P = TP / (TP + FP);
end

if (TP + FN) == 0
    R = 0;
else
    R = TP / (TP + FN);
end
end

function F = f_measure(P, R)
if (P + R) == 0
    F = 0;
else
    F = 2*P*R/(P+R);
end
end

function t = parse_threshold_from_name(name)
% Parses threshold for plotting/sweep CSV:
%   *_10pct.png              -> 0.10
%   *_T0.050.png             -> 0.050
%   *_L0.05_H0.15.png        -> 0.15 (uses High threshold)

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
