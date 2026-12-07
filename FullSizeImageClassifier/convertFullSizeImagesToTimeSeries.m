function timeSeries = convertFullSizeImagesToTimeSeries(imageRoot, outputCsv)
% convertFullSizeImagesToTimeSeries Build a timestamped Dew/Dry label table.
%
% Expected input folders:
%   imageRoot/Training/Dew/*.jpg
%   imageRoot/Training/Dry/*.jpg
%   imageRoot/Validation/Dew/*.jpg
%   imageRoot/Validation/Dry/*.jpg
%   imageRoot/Holdout/Dew/*.jpg
%   imageRoot/Holdout/Dry/*.jpg
%
% Image filenames must use YYYY-MM-DD_HH_MM_SS.jpg. Dew is encoded as 1 and
% Dry as 0. The split is preserved as metadata, but all splits are combined.
%
% Example:
%   timeSeries = convertFullSizeImagesToTimeSeries();
%   timeSeries = convertFullSizeImagesToTimeSeries(imageRoot, outputCsv);

    scriptDirectory = fileparts(mfilename('fullpath'));
    if nargin < 1 || isempty(imageRoot)
        imageRoot = fullfile(scriptDirectory, 'CuratedFullSizeImages');
    end
    if nargin < 2 || isempty(outputCsv)
        outputCsv = fullfile(scriptDirectory, 'curated_full_size_ground_truth.csv');
    end

    splits = {'Training', 'Validation', 'Holdout'};
    classes = {'Dew', 'Dry'};
    classLabels = [1, 0];

    timestamps = NaT(0, 1);
    labels = zeros(0, 1);
    humanLabels = strings(0, 1);
    splitNames = strings(0, 1);
    imageFilenames = strings(0, 1);
    imagePaths = strings(0, 1);
    invalidFiles = strings(0, 1);

    for splitIndex = 1:numel(splits)
        for classIndex = 1:numel(classes)
            classDirectory = fullfile(imageRoot, splits{splitIndex}, classes{classIndex});
            if ~isfolder(classDirectory)
                error('Expected class folder does not exist: %s', classDirectory);
            end

            imageFiles = dir(fullfile(classDirectory, '*.jpg'));
            for fileIndex = 1:numel(imageFiles)
                filename = imageFiles(fileIndex).name;
                token = regexp(filename, ...
                    '^(\d{4}-\d{2}-\d{2}_\d{2}_\d{2}_\d{2})\.jpg$', ...
                    'tokens', 'once', 'ignorecase');
                if isempty(token)
                    invalidFiles(end + 1, 1) = string(fullfile(classDirectory, filename)); %#ok<AGROW>
                    continue;
                end

                try
                    timestamp = datetime(token{1}, ...
                        'InputFormat', 'yyyy-MM-dd_HH_mm_ss');
                catch
                    invalidFiles(end + 1, 1) = string(fullfile(classDirectory, filename)); %#ok<AGROW>
                    continue;
                end

                timestamps(end + 1, 1) = timestamp; %#ok<AGROW>
                labels(end + 1, 1) = classLabels(classIndex); %#ok<AGROW>
                humanLabels(end + 1, 1) = string(classes{classIndex}); %#ok<AGROW>
                splitNames(end + 1, 1) = string(splits{splitIndex}); %#ok<AGROW>
                imageFilenames(end + 1, 1) = string(filename); %#ok<AGROW>
                imagePaths(end + 1, 1) = string(fullfile( ...
                    splits{splitIndex}, classes{classIndex}, filename)); %#ok<AGROW>
            end
        end
    end

    if ~isempty(invalidFiles)
        exampleCount = min(5, numel(invalidFiles));
        examples = strjoin(invalidFiles(1:exampleCount), newline);
        error('%d JPG file(s) have invalid timestamp filenames. Examples:\n%s', ...
            numel(invalidFiles), examples);
    end
    if isempty(timestamps)
        error('No JPG images found under %s', imageRoot);
    end

    timeSeries = table(timestamps, labels, humanLabels, splitNames, ...
        imageFilenames, imagePaths, 'VariableNames', ...
        {'timestamp', 'label', 'human_label', 'split', 'image_filename', 'image_path'});
    timeSeries = sortrows(timeSeries, {'timestamp', 'image_filename'});

    outputDirectory = fileparts(outputCsv);
    if ~isempty(outputDirectory) && ~isfolder(outputDirectory)
        mkdir(outputDirectory);
    end
    writetable(timeSeries, outputCsv);

    dewCount = sum(timeSeries.label == 1);
    dryCount = sum(timeSeries.label == 0);
    fprintf('Wrote %d rows (%d Dew, %d Dry) to %s\n', ...
        height(timeSeries), dewCount, dryCount, outputCsv);
end
