% Author: Joshua Larsen
%
% Description: This will generate the truncated test comparing all sensors
%              as well as the neural network holdout data set. This test
%              will limit the time samples to the nearest time sample for
%              each image in the neural network data set.

% First, read all the holdout images and determine their classes, creating
% a time series of when our observations occurred.
[timeStampsHoldout, trueLabelsHoldout] = getTimeStampsHoldoutDataset();

% Next, load the efficient net, process all of the images in the pipeline
% and return a series of neural network predictions using the saved
% efficientnet model.
neuralNetworkPredictions = processImages();

% Next, load the sensor data, then interpolate it pulling the nearest
% neighbor to the timeStampHoldout.
sensorFile = fullfile(fileparts(mfilename('fullpath')), '..', 'sensorData.csv');
sensorReadings = getSensorReadings(timeStampsHoldout, sensorFile);

% Remove rows with missing sensor values, keeping every prediction source
% aligned to the same holdout observations. Unmatched sensor times are NaN.
sensorVariables = sensorReadings.Properties.VariableNames(3:end);
sensorValues = sensorReadings{:, sensorVariables};
validSensorRows = all(isfinite(sensorValues) & sensorValues ~= 9999, 2);
timeStampsHoldout = timeStampsHoldout(validSensorRows);
trueLabelsHoldout = trueLabelsHoldout(validSensorRows);
neuralNetworkPredictions = neuralNetworkPredictions(validSensorRows);
sensorReadings = sensorReadings(validSensorRows, :);

% Next, combine the sensor predictions and neural network predictions.
% Generate a series of accuracy matrices treating each one like a pair of
% predictions + true labels to generate Accuracy, Precision, Recall, and
% F1 scores of each prediction source against each other. Save these both
% to a png file as well as a csv file.
generateMetricsOfMerit(trueLabelsHoldout, neuralNetworkPredictions, sensorReadings);

% Lastly, generate the sensors performance matrix, where each of the eight
% sensors plus neural network are compared against each other as if one was
% a ground truth. We will generate four matrices - Accuracy, Precision, F1,
% and Recall.
generateSensorsPerformanceMatrix(trueLabelsHoldout, neuralNetworkPredictions, sensorReadings);

function [timeStampsHoldout, trueLabelsHoldout] = getTimeStampsHoldoutDataset()
%GETTIMESTAMPSHOLDOUTDATASET Read timestamps and labels for holdout images.
%   Reads the generated ground-truth table and returns its Holdout rows in
%   timestamp order. Labels use 1 for Dew and 0 for Dry.

    scriptDirectory = fileparts(mfilename('fullpath'));
    groundTruthFile = fullfile(scriptDirectory, 'curated_full_size_ground_truth.csv');
    if ~isfile(groundTruthFile)
        error('getTimeStampsHoldoutDataset:MissingGroundTruthFile', ...
            'Ground-truth CSV not found: %s', groundTruthFile);
    end

    groundTruth = readtable(groundTruthFile, 'TextType', 'string');
    requiredVariables = {'timestamp', 'label', 'split', 'image_filename'};
    missingVariables = setdiff(requiredVariables, groundTruth.Properties.VariableNames);
    if ~isempty(missingVariables)
        error('getTimeStampsHoldoutDataset:InvalidGroundTruthTable', ...
            'Ground-truth CSV is missing required column(s): %s', ...
            strjoin(missingVariables, ', '));
    end

    holdoutRows = strcmpi(string(groundTruth.split), 'Holdout');
    holdoutGroundTruth = groundTruth(holdoutRows, :);
    if isempty(holdoutGroundTruth)
        error('getTimeStampsHoldoutDataset:NoHoldoutRows', ...
            'No Holdout rows found in %s.', groundTruthFile);
    end

    timestamps = holdoutGroundTruth.timestamp;
    if ~isdatetime(timestamps)
        try
            timestamps = datetime(string(timestamps), ...
                'InputFormat', 'dd-MMM-yyyy HH:mm:ss', 'Locale', 'en_US');
        catch exception
            error('getTimeStampsHoldoutDataset:InvalidTimestamps', ...
                'Could not parse timestamps in %s: %s', ...
                groundTruthFile, exception.message);
        end
    end
    labels = double(holdoutGroundTruth.label);
    if any(isnat(timestamps)) || any(~ismember(labels, [0, 1]))
        error('getTimeStampsHoldoutDataset:InvalidHoldoutData', ...
            'Holdout rows must have valid timestamps and labels coded as 0 or 1.');
    end

    [~, sortOrder] = sortrows(table(timestamps, ...
        string(holdoutGroundTruth.image_filename)), [1, 2]);
    timeStampsHoldout = timestamps(sortOrder);
    trueLabelsHoldout = labels(sortOrder);
end

function neuralNetworkPredictions = processImages()
%PROCESSIMAGES Predict Dew/Dry labels for holdout images with EfficientNet-B0.
%   Returns numeric labels in the same timestamp/filename order as
%   getTimeStampsHoldoutDataset: 1 for Dew and 0 for Dry.

    scriptDirectory = fileparts(mfilename('fullpath'));
    groundTruthFile = fullfile(scriptDirectory, 'curated_full_size_ground_truth.csv');
    modelFile = fullfile(scriptDirectory, 'TrainedModels', 'efficientnetb0_wetDry.mat');
    imageRoot = fullfile(scriptDirectory, 'CuratedFullSizeImages');

    if ~isfile(groundTruthFile)
        error('processImages:MissingGroundTruthFile', ...
            'Ground-truth CSV not found: %s', groundTruthFile);
    end
    if ~isfile(modelFile)
        error('processImages:MissingModelFile', ...
            'EfficientNet-B0 model not found: %s', modelFile);
    end

    groundTruth = readtable(groundTruthFile, 'TextType', 'string');
    requiredVariables = {'timestamp', 'split', 'image_filename', 'image_path'};
    missingVariables = setdiff(requiredVariables, groundTruth.Properties.VariableNames);
    if ~isempty(missingVariables)
        error('processImages:InvalidGroundTruthTable', ...
            'Ground-truth CSV is missing required column(s): %s', ...
            strjoin(missingVariables, ', '));
    end

    holdoutRows = strcmpi(string(groundTruth.split), 'Holdout');
    holdoutGroundTruth = groundTruth(holdoutRows, :);
    if isempty(holdoutGroundTruth)
        error('processImages:NoHoldoutRows', ...
            'No Holdout rows found in %s.', groundTruthFile);
    end
    timestamps = holdoutGroundTruth.timestamp;
    if ~isdatetime(timestamps)
        timestamps = datetime(string(timestamps), ...
            'InputFormat', 'dd-MMM-yyyy HH:mm:ss', 'Locale', 'en_US');
    end
    [~, sortOrder] = sortrows(table(timestamps, ...
        string(holdoutGroundTruth.image_filename)), [1, 2]);
    holdoutGroundTruth = holdoutGroundTruth(sortOrder, :);

    model = load(modelFile, 'trainedNet', 'classNames', 'inputSize');
    requiredModelVariables = {'trainedNet', 'classNames', 'inputSize'};
    if ~all(isfield(model, requiredModelVariables))
        error('processImages:InvalidModelFile', ...
            'Model file must contain trainedNet, classNames, and inputSize.');
    end
    classNames = model.classNames;
    if ischar(classNames) || isstring(classNames)
        classNames = cellstr(classNames);
    end
    if ~all(ismember({'Dew', 'Dry'}, classNames))
        error('processImages:InvalidModelClasses', ...
            'EfficientNet-B0 model must include Dew and Dry classes.');
    end

    relativeImagePaths = string(holdoutGroundTruth.image_path);
    imagePaths = fullfile(imageRoot, relativeImagePaths);
    missingImages = ~isfile(imagePaths);
    if any(missingImages)
        firstMissing = find(missingImages, 1);
        error('processImages:MissingHoldoutImage', ...
            'Holdout image not found: %s', imagePaths(firstMissing));
    end

    holdoutImages = imageDatastore(cellstr(imagePaths), 'ReadFcn', @imread);
    networkInputSize = model.inputSize;
    augmentedImages = augmentedImageDatastore(networkInputSize(1:2), holdoutImages, ...
        'ColorPreprocessing', 'gray2rgb');
    scores = minibatchpredict(model.trainedNet, augmentedImages, ...
        'ExecutionEnvironment', 'auto');
    predictedClassNames = string(scores2label(scores, classNames));
    neuralNetworkPredictions = zeros(numel(predictedClassNames), 1);
    neuralNetworkPredictions(predictedClassNames == "Dew") = 1;

    if numel(neuralNetworkPredictions) ~= height(holdoutGroundTruth) || ...
            any(~ismember(predictedClassNames, ["Dew", "Dry"]))
        error('processImages:UnexpectedPredictionOutput', ...
            'Model predictions did not match the holdout rows or expected classes.');
    end
end

function sensorReadings = getSensorReadings(timeStampsHoldout, sensorFile)
%GETSENSORREADINGS Find the nearest hourly sensor row within one hour.
%   Returns one table row per requested timestamp, preserving request order.
%   Unmatched rows contain NaT and NaN. Sensor values such as 9999 are kept
%   as recorded for downstream handling.

    if nargin < 2 || isempty(sensorFile)
        scriptDirectory = fileparts(mfilename('fullpath'));
        sensorFile = fullfile(scriptDirectory, '..', 'sensorData.csv');
    end
    if isempty(timeStampsHoldout) || ~isdatetime(timeStampsHoldout) || ...
            any(isnat(timeStampsHoldout))
        error('getSensorReadings:InvalidHoldoutTimestamps', ...
            'Holdout timestamps must be a nonempty datetime array without NaT values.');
    end
    if ~isfile(sensorFile)
        error('getSensorReadings:MissingSensorFile', ...
            'Sensor data CSV not found: %s', sensorFile);
    end

    % The first three rows are summary material; readtable imports them as
    % data before the actual column header, as in sensorGroundTruthCombiner.m.
    rawSensorData = readtable(sensorFile);
    if width(rawSensorData) ~= 10 || height(rawSensorData) <= 3
        error('getSensorReadings:InvalidSensorFile', ...
            'Expected the 10-column sensor CSV with summary rows and hourly data.');
    end
    rawSensorData = rawSensorData(4:end, :);

    sensorTimes = rawSensorData.Var1;
    if ~isdatetime(sensorTimes)
        sensorTimeText = string(sensorTimes);
        try
            sensorTimes = datetime(sensorTimeText, ...
                'InputFormat', 'yyyy-MM-dd HH:mm');
        catch exception
            error('getSensorReadings:InvalidSensorTimestamps', ...
                'Could not parse sensor timestamps in %s: %s', ...
                sensorFile, exception.message);
        end
    end
    % The final CSV sensor is a neural-network stream and is excluded from
    % this comparison, leaving the eight physical sensor channels.
    sensorValues = rawSensorData{:, 2:9};
    if ~isnumeric(sensorValues) || any(isnat(sensorTimes)) || ...
            any(~isfinite(sensorValues), 'all')
        error('getSensorReadings:InvalidSensorData', ...
            'Sensor rows must have valid timestamps and numeric readings.');
    end

    % Sort first so an exact midpoint tie consistently selects the earlier
    % sensor timestamp.
    [sensorTimes, sensorOrder] = sort(sensorTimes);
    sensorValues = sensorValues(sensorOrder, :);
    requestedTimes = timeStampsHoldout(:);
    matchedSensorTimes = NaT(size(requestedTimes));
    matchedValues = NaN(numel(requestedTimes), size(sensorValues, 2));
    for timestampIndex = 1:numel(requestedTimes)
        [nearestDistance, nearestIndex] = min(abs( ...
            sensorTimes - requestedTimes(timestampIndex)));
        if nearestDistance <= hours(1)
            matchedSensorTimes(timestampIndex) = sensorTimes(nearestIndex);
            matchedValues(timestampIndex, :) = sensorValues(nearestIndex, :);
        end
    end

    sensorColumnNames = {'EconetSWEB', 'EconetCART', 'EconetSensor', ...
        'StationSWEB', 'StationCART', 'GridSWEB', 'GridCART', ...
        'FieldSensorsSans3'};
    sensorReadings = array2table(matchedValues, ...
        'VariableNames', sensorColumnNames);
    sensorReadings = addvars(sensorReadings, requestedTimes, ...
        matchedSensorTimes, 'Before', 1, ...
        'NewVariableNames', {'HoldoutTimestamp', 'SensorTimestamp'});
end

function generateMetricsOfMerit(trueLabels, neuralNetworkPredictions, sensorReadings)
%GENERATEMETRICSOFMERIT Compare each predictor with holdout human labels.
%   Dew (1) is the positive class. Writes one CSV per predictor with the
%   confusion counts and Accuracy, Precision, Recall, and F1.

    trueLabels = double(trueLabels(:));
    neuralNetworkPredictions = double(neuralNetworkPredictions(:));
    if isempty(trueLabels) || any(~ismember(trueLabels, [0, 1]))
        error('generateMetricsOfMerit:InvalidTruthLabels', ...
            'Holdout truth labels must be a nonempty vector coded as 0 or 1.');
    end
    if numel(neuralNetworkPredictions) ~= numel(trueLabels)
        error('generateMetricsOfMerit:LengthMismatch', ...
            'Neural network predictions and holdout truth labels must have equal length.');
    end
    if ~istable(sensorReadings) || height(sensorReadings) ~= numel(trueLabels)
        error('generateMetricsOfMerit:InvalidSensorReadings', ...
            'Sensor readings must be a table with one row per holdout truth label.');
    end

    scriptDirectory = fileparts(mfilename('fullpath'));
    outputDirectory = fullfile(scriptDirectory, 'MetricsOfMerit');
    if ~isfolder(outputDirectory)
        mkdir(outputDirectory);
    end

    comparisons = cell(0, 2);
    comparisons(end + 1, :) = {'EfficientNetB0', neuralNetworkPredictions};
    sensorVariableNames = sensorReadings.Properties.VariableNames;
    metadataVariables = {'HoldoutTimestamp', 'SensorTimestamp'};
    predictorVariables = setdiff(sensorVariableNames, metadataVariables, 'stable');
    for variableIndex = 1:numel(predictorVariables)
        predictorName = predictorVariables{variableIndex};
        values = sensorReadings.(predictorName);
        if ~isnumeric(values) || ~isvector(values) || numel(values) ~= numel(trueLabels)
            error('generateMetricsOfMerit:InvalidSensorColumn', ...
                'Sensor column %s must contain one numeric value per holdout row.', predictorName);
        end
        comparisons(end + 1, :) = {predictorName, double(values(:))}; %#ok<AGROW>
    end

    for comparisonIndex = 1:size(comparisons, 1)
        comparisonName = comparisons{comparisonIndex, 1};
        predictions = comparisons{comparisonIndex, 2};
        validRows = ismember(trueLabels, [0, 1]) & ismember(predictions, [0, 1]);
        if ~any(validRows)
            warning('generateMetricsOfMerit:NoValidRows', ...
                'Skipping %s because it has no valid binary predictions.', comparisonName);
            continue;
        end

        truth = trueLabels(validRows) == 1;
        predicted = predictions(validRows) == 1;
        truePositive = sum(predicted & truth);
        falsePositive = sum(predicted & ~truth);
        trueNegative = sum(~predicted & ~truth);
        falseNegative = sum(~predicted & truth);
        validSampleCount = numel(truth);

        accuracy = (truePositive + trueNegative) / validSampleCount;
        precision = truePositive / max(truePositive + falsePositive, 1);
        recall = truePositive / max(truePositive + falseNegative, 1);
        f1 = 2 * precision * recall / max(precision + recall, eps);
        metrics = table(string(comparisonName), "Dew", validSampleCount, ...
            truePositive, falsePositive, trueNegative, falseNegative, ...
            accuracy, precision, recall, f1, ...
            'VariableNames', {'Comparison', 'PositiveClass', 'ValidSamples', ...
            'TruePositive', 'FalsePositive', 'TrueNegative', 'FalseNegative', ...
            'Accuracy', 'Precision', 'Recall', 'F1'});

        outputFile = fullfile(outputDirectory, [comparisonName, '_metrics.csv']);
        writetable(metrics, outputFile);
    end
    fprintf('Saved comparison metric CSV files in %s\n', outputDirectory);
end

function generateSensorsPerformanceMatrix(trueLabelsHoldout, neuralNetworkPredictions, sensorReadings)
%GENERATESENSORSPERFORMANCEMATRIX Calculate pairwise source metrics.
%   Rows are reference sources and columns are prediction sources. Sources
%   include human Holdout labels, EfficientNet-B0, and the eight sensors.
%   Dew (1) is positive. Writes Accuracy, Precision, Recall, and F1 matrices
%   as CSV files and a PNG containing all four heatmaps.

    trueLabelsHoldout = double(trueLabelsHoldout(:));
    neuralNetworkPredictions = double(neuralNetworkPredictions(:));
    if isempty(trueLabelsHoldout) || ...
            numel(neuralNetworkPredictions) ~= numel(trueLabelsHoldout)
        error('generateSensorsPerformanceMatrix:InvalidInputLengths', ...
            'Truth labels and neural network predictions must be nonempty and equal in length.');
    end
    if ~istable(sensorReadings) || height(sensorReadings) ~= numel(trueLabelsHoldout)
        error('generateSensorsPerformanceMatrix:InvalidSensorReadings', ...
            'Sensor readings must have one row per Holdout label.');
    end

    metadataVariables = {'HoldoutTimestamp', 'SensorTimestamp'};
    sensorNames = setdiff(sensorReadings.Properties.VariableNames, ...
        metadataVariables, 'stable');
    if numel(sensorNames) ~= 8
        error('generateSensorsPerformanceMatrix:UnexpectedSensorCount', ...
            'Expected eight sensor columns after excluding metadata; found %d.', ...
            numel(sensorNames));
    end
    sensorValues = sensorReadings{:, sensorNames};
    if ~isnumeric(sensorValues) || size(sensorValues, 1) ~= numel(trueLabelsHoldout)
        error('generateSensorsPerformanceMatrix:InvalidSensorValues', ...
            'Sensor columns must contain numeric readings aligned with Holdout labels.');
    end

    sourceNames = [{'HumanGroundTruth', 'EfficientNetB0'}, sensorNames];
    sourceValues = [trueLabelsHoldout, neuralNetworkPredictions, sensorValues];
    numberOfSources = numel(sourceNames);
    accuracyMatrix = NaN(numberOfSources);
    precisionMatrix = NaN(numberOfSources);
    recallMatrix = NaN(numberOfSources);
    f1Matrix = NaN(numberOfSources);

    for referenceIndex = 1:numberOfSources
        reference = sourceValues(:, referenceIndex);
        for predictionIndex = 1:numberOfSources
            prediction = sourceValues(:, predictionIndex);
            validRows = isfinite(reference) & isfinite(prediction) & ...
                ismember(reference, [0, 1]) & ismember(prediction, [0, 1]);
            if ~any(validRows)
                continue;
            end

            truth = reference(validRows) == 1;
            predicted = prediction(validRows) == 1;
            truePositive = sum(predicted & truth);
            falsePositive = sum(predicted & ~truth);
            trueNegative = sum(~predicted & ~truth);
            falseNegative = sum(~predicted & truth);

            accuracyMatrix(referenceIndex, predictionIndex) = ...
                (truePositive + trueNegative) / numel(truth);
            precision = safeMetricRatio(truePositive, truePositive + falsePositive);
            recall = safeMetricRatio(truePositive, truePositive + falseNegative);
            precisionMatrix(referenceIndex, predictionIndex) = precision;
            recallMatrix(referenceIndex, predictionIndex) = recall;
            f1Matrix(referenceIndex, predictionIndex) = ...
                safeMetricRatio(2 * precision * recall, precision + recall);
        end
    end

    scriptDirectory = fileparts(mfilename('fullpath'));
    outputDirectory = fullfile(scriptDirectory, 'MetricsOfMerit', ...
        'SensorsPerformanceMatrix');
    if ~isfolder(outputDirectory)
        mkdir(outputDirectory);
    end

    metricNames = {'Accuracy', 'Precision', 'Recall', 'F1'};
    metricMatrices = {accuracyMatrix, precisionMatrix, recallMatrix, f1Matrix};
    for metricIndex = 1:numel(metricNames)
        metricTable = array2table(metricMatrices{metricIndex}, ...
            'VariableNames', sourceNames, 'RowNames', sourceNames);
        outputFile = fullfile(outputDirectory, ...
            [metricNames{metricIndex}, 'Matrix.csv']);
        writetable(metricTable, outputFile, 'WriteRowNames', true);
    end

    performanceFigure = figure('Name', 'Sensor and Neural Network Performance', ...
        'Color', 'w', 'Visible', 'off');
    tiledlayout(performanceFigure, 2, 2, ...
        'TileSpacing', 'compact', 'Padding', 'compact');
    for metricIndex = 1:numel(metricNames)
        nexttile;
        chart = heatmap(sourceNames, sourceNames, metricMatrices{metricIndex}, ...
            'MissingDataColor', [0.85, 0.85, 0.85], ...
            'MissingDataLabel', 'No comparison');
        chart.Title = metricNames{metricIndex};
        chart.XLabel = 'Prediction source';
        chart.YLabel = 'Reference source';
        chart.ColorLimits = [0, 1];
    end
    exportgraphics(performanceFigure, ...
        fullfile(outputDirectory, 'SensorsPerformanceMatrices.png'), ...
        'Resolution', 200);
    close(performanceFigure);
    fprintf('Saved pairwise performance matrices in %s\n', outputDirectory);
end

function value = safeMetricRatio(numerator, denominator)
    if denominator == 0 || isnan(denominator)
        value = NaN;
    else
        value = numerator / denominator;
    end
end
