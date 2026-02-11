function img = readRawRGB(filename, width, height, mode)
%READRAWRGB Read RGB RAW (uint8) into HxWx3 image.
%
% mode:
%   'interleaved' : RGBRGBRGB... (per pixel)
%   'planar'      : RRR... GGG... BBB... (channel planes)
%
% If mode is not given, default to 'interleaved'.

    if nargin < 4
        mode = 'interleaved';
    end

    fid = fopen(filename, 'rb');
    if fid < 0
        error('Cannot open file: %s', filename);
    end

    expected = width * height * 3;
    data = fread(fid, expected, 'uint8=>uint8');
    fclose(fid);

    if numel(data) ~= expected
        error('File size mismatch. Expected %d bytes, got %d bytes.', expected, numel(data));
    end

    switch lower(mode)
        case 'interleaved'
            % data: [R G B R G B ...]
            data = reshape(data, [3, width, height]);
            img  = permute(data, [3, 2, 1]); % H x W x 3

        case 'planar'
            % data: [R plane][G plane][B plane]
            planeSize = width * height;
            R = reshape(data(1:planeSize),               [width, height])';
            G = reshape(data(planeSize+1:2*planeSize),   [width, height])';
            B = reshape(data(2*planeSize+1:3*planeSize), [width, height])';
            img = cat(3, R, G, B);

        otherwise
            error("Unknown mode '%s'. Use 'interleaved' or 'planar'.", mode);
    end
end
