clear; clc; close all;

% --- Robust project root (works no matter where you run from) ---
thisFile = mfilename('fullpath');          % full path to sobel.m
thisDir  = fileparts(thisFile);            % .../codes/1A
rootDir  = fileparts(fileparts(thisDir));  % go up two levels -> project root

addpath(fullfile(rootDir, 'codes'));       % adds /codes where readRawRGB.m lives

imgDir = fullfile(rootDir, 'content');
outDir = fullfile(rootDir, 'outputs', '1A');
if ~exist(outDir, 'dir'), mkdir(outDir); end

W = 481; H = 321;
files = {'Bird.raw', 'Deer.raw'};

% Sobel kernels
Sx = [ -1 0 1; -2 0 2; -1 0 1 ];
Sy = [  1 2 1;  0 0 0; -1 -2 -1 ];

for k = 1:numel(files)
    name = files{k};
    base = erase(name, '.raw');
    inPath = fullfile(imgDir, name);

    rgb = readRawRGB(inPath, W, H, 'interleaved'); % change to 'planar' if needed

    % quick sanity display
    figure(1); imshow(rgb); title(base); drawnow;

    % RGB -> grayscale (required formula)
    R = double(rgb(:,:,1));
    G = double(rgb(:,:,2));
    B = double(rgb(:,:,3));
    gray = 0.2989*R + 0.5870*G + 0.1140*B;

    % Sobel gradients
    Gx = conv2(gray, Sx, 'same');
    Gy = conv2(gray, Sy, 'same');

    % Magnitude
    mag = sqrt(Gx.^2 + Gy.^2);

    % Normalize to [0,255] for visualization
    GxN = normTo255(Gx);
    GyN = normTo255(Gy);
    magN = normTo255(mag);

    imwrite(uint8(GxN), fullfile(outDir, base + "_Gx.png"));
    imwrite(uint8(GyN), fullfile(outDir, base + "_Gy.png"));
    imwrite(uint8(magN), fullfile(outDir, base + "_Mag.png"));

    % Threshold sweep
    percList = [5 8 10 12 15];
    maxMag = max(mag(:));

    for p = percList
        T = (p/100) * maxMag;
        edgeMask = mag >= T;               % 1=edge
        edgeImg  = uint8(~edgeMask) * 255; % edge=0, background=255
        imwrite(edgeImg, fullfile(outDir, base + "_Edge_" + p + "pct.png"));
    end

    fprintf('%s done. maxMag=%.3f\n', base, maxMag);
end

function out = normTo255(A)
    A = double(A);
    mn = min(A(:));
    mx = max(A(:));
    if mx == mn
        out = zeros(size(A));
    else
        out = (A - mn) * (255 / (mx - mn));
    end
end
