clear; clc; close all;

% --- Robust project root ---
thisFile = mfilename('fullpath');
thisDir  = fileparts(thisFile);
rootDir  = fileparts(fileparts(thisDir));

imgDir = fullfile(rootDir, 'content');
outDir = fullfile(rootDir, 'outputs', '1C');
if ~exist(outDir, 'dir'), mkdir(outDir); end

% ---- Verify toolbox availability ----
if isempty(which('edgesDetect'))
    error('edgesDetect not found. Install pdollar/edges and pdollar/toolbox (Add-Ons) or add them to path.');
end

% ---- Load pre-trained model ----
m = load('modelBsds');
model = m.model;

% ---- Tuned options (your version uses model.opts internally) ----
model.opts.multiscale = 1;   % boosts continuity/confidence
model.opts.sharpen    = 2;   % crisper edges
model.opts.nms        = 1;   % internal non-maximum suppression (if supported)

files = {'Bird.jpg', 'Deer.jpg'};

% Use thresholds as fractions of max(E) to avoid blank outputs
thrFracBird = [0.12 0.18 0.25 0.32];
thrFracDeer = [0.20 0.25 0.35 0.45];

for k = 1:numel(files)
    name = files{k};
    base = erase(name, '.jpg');

    I = imread(fullfile(imgDir, name)); % RGB input

    % Probability edge map (values roughly in [0,1], but scale varies by image)
    E = edgesDetect(I, model);

    mn = min(E(:)); mx = max(E(:)); mu = mean(E(:));
    fprintf('%s: min=%.4f max=%.4f mean=%.4f\n', base, mn, mx, mu);

    % Save probability map for visualization
    probOut = fullfile(outDir, base + "_SE_prob.png");
    imwrite(uint8(255 * mat2gray(E)), probOut);

    % Thresholds based on max(E)
    if strcmp(base,'Bird')
        thrList = mx * thrFracBird;
    else
        thrList = mx * thrFracDeer;
    end


    % Save binarized maps
    for i = 1:numel(thrList)
        t = thrList(i);
        BW = E > t;                 % 1 where edge
        BWimg = uint8(~BW) * 255;   % edge=0, background=255
        outName = sprintf('%s_SE_bin_T%.3f.png', base, t);
        imwrite(BWimg, fullfile(outDir, outName));
    end

    fprintf('%s: saved SE prob + %d bin maps\n\n', base, numel(thrList));

    % ---- Grid view: prob + 4 thresholds ----
    figure('Name', base + " - Structured Edge", 'NumberTitle','off');

    subplot(2,3,1);
    imshow(imread(probOut));
    title('SE prob map');

    for i = 1:numel(thrList)
        t = thrList(i);
        binImg = imread(fullfile(outDir, sprintf('%s_SE_bin_T%.3f.png', base, t)));
        subplot(2,3,i+1);
        imshow(binImg);
        title(sprintf('T=%.3f', t));
    end
end
