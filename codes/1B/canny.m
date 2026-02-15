clear; clc; close all;

% --- Robust project root (works no matter where you run from) ---
thisFile = mfilename('fullpath');          % full path to canny.m
thisDir  = fileparts(thisFile);            % .../codes/1B
rootDir  = fileparts(fileparts(thisDir));  % project root

imgDir = fullfile(rootDir, 'content');
outDir = fullfile(rootDir, 'outputs', '1B');
if ~exist(outDir, 'dir'), mkdir(outDir); end

files = {'Bird.jpg', 'Deer.jpg'};

% Threshold pairs to try: [low high] in [0,1]
% (low should be < high)
thPairs = [
    0.05 0.15
    0.08 0.20
    0.10 0.25
    0.12 0.30
    0.15 0.35
];

for k = 1:numel(files)
    name = files{k};
    base = erase(name, '.jpg');

    I = imread(fullfile(imgDir, name));
    if size(I,3) == 3
        Ig = rgb2gray(I);
    else
        Ig = I;
    end

    % Save grayscale (optional but useful for report sanity)
    imwrite(Ig, fullfile(outDir, base + "_gray.png"));

    % Run Canny for each threshold pair
    for i = 1:size(thPairs,1)
        low  = thPairs(i,1);
        high = thPairs(i,2);

        % Canny edge map (logical)
        E = edge(Ig, 'canny', [low high]);

        % Convert to required binary format: edge=0, background=255
        Eimg = uint8(~E) * 255;

        outName = sprintf('%s_Canny_L%.2f_H%.2f.png', base, low, high);
        imwrite(Eimg, fullfile(outDir, outName));
    end

    fprintf('%s: saved %d Canny edge maps\n', base, size(thPairs,1));
end
