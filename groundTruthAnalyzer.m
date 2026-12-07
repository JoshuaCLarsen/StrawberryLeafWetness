% Author: Joshua Larsen
%
% Compare each sensor against the other sensors and against the human-scored
% ground truth. Dew is the positive class (1), Dry is the negative class (0),
% and rows containing missing/invalid values such as 9999 are excluded.

clear; clc; close all;

%% Load data and identify sensor and ground-truth columns.
inputFile = "sensorsGroundtruthAddition.csv";
sensorData = readtable(inputFile, 'VariableNamingRule', 'preserve');

variableNames = string(sensorData.Properties.VariableNames);
requiredVariables = ["Timestamp", "HumanGroundTruth"];
if ~all(ismember(requiredVariables, variableNames))
    error('Input table must contain Timestamp and HumanGroundTruth columns.');
end

sensorColumnNames = variableNames(~ismember(variableNames, requiredVariables));
if isempty(sensorColumnNames)
    error('No sensor columns were found in %s.', inputFile);
end
sensorNames = sensorColumnNames(:);
sensorValues = sensorData{:, cellstr(sensorColumnNames)};
groundTruth = sensorData.('HumanGroundTruth');

if ~isnumeric(sensorValues) || ~isnumeric(groundTruth)
    error('Sensor and ground-truth columns must contain numeric 0/1 values.');
end

%% Compare each sensor with every other sensor.
numSensors = numel(sensorNames);
pairwiseAccuracy = NaN(numSensors, numSensors);
pairwisePrecision = NaN(numSensors, numSensors);
pairwiseRecall = NaN(numSensors, numSensors);
pairwiseF1 = NaN(numSensors, numSensors);

numPairs = numSensors * (numSensors - 1);
referenceSensor = strings(numPairs, 1);
predictionSensor = strings(numPairs, 1);
validPairCount = zeros(numPairs, 1);
pairAccuracy = NaN(numPairs, 1);
pairPrecision = NaN(numPairs, 1);
pairRecall = NaN(numPairs, 1);
pairF1 = NaN(numPairs, 1);
pairIndex = 0;

for referenceIndex = 1:numSensors
    truth = sensorValues(:, referenceIndex);
    for predictionIndex = 1:numSensors
        if predictionIndex == referenceIndex
            continue;
        end

        prediction = sensorValues(:, predictionIndex);
        [nValid, accuracy, precision, recall, f1] = ...
            generateMetricsOfMerit(prediction, truth);

        pairwiseAccuracy(referenceIndex, predictionIndex) = accuracy;
        pairwisePrecision(referenceIndex, predictionIndex) = precision;
        pairwiseRecall(referenceIndex, predictionIndex) = recall;
        pairwiseF1(referenceIndex, predictionIndex) = f1;

        pairIndex = pairIndex + 1;
        referenceSensor(pairIndex) = sensorNames(referenceIndex);
        predictionSensor(pairIndex) = sensorNames(predictionIndex);
        validPairCount(pairIndex) = nValid;
        pairAccuracy(pairIndex) = accuracy;
        pairPrecision(pairIndex) = precision;
        pairRecall(pairIndex) = recall;
        pairF1(pairIndex) = f1;
    end
end

pairwiseResults = table(referenceSensor, predictionSensor, validPairCount, ...
    pairAccuracy, pairPrecision, pairRecall, pairF1, ...
    'VariableNames', {'ReferenceSensor', 'PredictionSensor', 'ValidPairCount', ...
    'Accuracy', 'Precision', 'Recall', 'F1'});

%% Compare each sensor against human ground truth.
validGroundTruth = ismember(groundTruth, [0, 1]);
nGroundTruthRows = sum(validGroundTruth);
groundTruthAccuracy = NaN(numSensors, 1);
groundTruthPrecision = NaN(numSensors, 1);
groundTruthRecall = NaN(numSensors, 1);
groundTruthF1 = NaN(numSensors, 1);
validGroundTruthPairCount = zeros(numSensors, 1);

for sensorIndex = 1:numSensors
    [nValid, accuracy, precision, recall, f1] = ...
        generateMetricsOfMerit(sensorValues(:, sensorIndex), groundTruth);
    validGroundTruthPairCount(sensorIndex) = nValid;
    groundTruthAccuracy(sensorIndex) = accuracy;
    groundTruthPrecision(sensorIndex) = precision;
    groundTruthRecall(sensorIndex) = recall;
    groundTruthF1(sensorIndex) = f1;
end

groundTruthResults = table(sensorNames, validGroundTruthPairCount, ...
    groundTruthAccuracy, groundTruthPrecision, groundTruthRecall, groundTruthF1, ...
    'VariableNames', {'Sensor', 'ValidPairCount', 'Accuracy', ...
    'Precision', 'Recall', 'F1'});

%% Save labeled result tables.
writetable(pairwiseResults, "sensorPairwiseMetrics.csv");
writetable(groundTruthResults, "sensorGroundTruthMetrics.csv");

%% Plot pairwise metric heatmaps.
pairwiseFigure = figure('Name', 'Sensor Pairwise Metrics', 'Color', 'w');
tiledlayout(pairwiseFigure, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
addMetricHeatmap(sensorNames, pairwiseAccuracy, 'Accuracy');
addMetricHeatmap(sensorNames, pairwisePrecision, 'Precision');
addMetricHeatmap(sensorNames, pairwiseRecall, 'Recall');
addMetricHeatmap(sensorNames, pairwiseF1, 'F1');
exportgraphics(pairwiseFigure, "sensorPairwiseMetricHeatmaps.png", 'Resolution', 200);

%% Plot metrics against human ground truth.
groundTruthFigure = figure('Name', 'Sensor Metrics Against Human Ground Truth', ...
    'Color', 'w');
tiledlayout(groundTruthFigure, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
addGroundTruthBarChart(sensorNames, groundTruthAccuracy, 'Accuracy');
addGroundTruthBarChart(sensorNames, groundTruthPrecision, 'Precision');
addGroundTruthBarChart(sensorNames, groundTruthRecall, 'Recall');
addGroundTruthBarChart(sensorNames, groundTruthF1, 'F1');
exportgraphics(groundTruthFigure, "sensorGroundTruthMetricBars.png", 'Resolution', 200);

fprintf(['Analyzed %d sensors. Human ground truth is available on %d of %d rows; ' ...
    'each sensor comparison also excludes invalid sensor readings.\n'], ...
    numSensors, nGroundTruthRows, height(sensorData));
fprintf('Wrote sensorPairwiseMetrics.csv, sensorGroundTruthMetrics.csv, and metric plots.\n');

%% Local functions
function [nValid, accuracy, precision, recall, f1] = ...
        generateMetricsOfMerit(prediction, truth)
    % Keep only aligned, finite binary labels (0 = Dry, 1 = Dew).
    prediction = double(prediction(:));
    truth = double(truth(:));
    valid = isfinite(prediction) & isfinite(truth) & ...
        ismember(prediction, [0, 1]) & ismember(truth, [0, 1]);
    prediction = prediction(valid);
    truth = truth(valid);
    nValid = numel(truth);

    accuracy = NaN;
    precision = NaN;
    recall = NaN;
    f1 = NaN;
    if nValid == 0
        return;
    end

    % Dew (1) is positive; Dry (0) is negative.
    truePositive = sum(prediction == 1 & truth == 1);
    trueNegative = sum(prediction == 0 & truth == 0);
    falsePositive = sum(prediction == 1 & truth == 0);
    falseNegative = sum(prediction == 0 & truth == 1);

    accuracy = (truePositive + trueNegative) / nValid;
    precision = safeRatio(truePositive, truePositive + falsePositive);
    recall = safeRatio(truePositive, truePositive + falseNegative);
    f1 = safeRatio(2 * precision * recall, precision + recall);
end

function value = safeRatio(numerator, denominator)
    if denominator == 0 || isnan(denominator)
        value = NaN;
    else
        value = numerator / denominator;
    end
end

function addMetricHeatmap(sensorNames, values, metricName)
    nexttile;
    chart = heatmap(sensorNames, sensorNames, values, ...
        'MissingDataColor', [0.85, 0.85, 0.85], ...
        'MissingDataLabel', 'No comparison');
    chart.Title = metricName;
    chart.XLabel = 'Prediction sensor';
    chart.YLabel = 'Reference sensor';
    chart.ColorLimits = [0, 1];
end

function addGroundTruthBarChart(sensorNames, values, metricName)
    nexttile;
    bar(values);
    title(metricName);
    xticks(1:numel(sensorNames));
    xticklabels(sensorNames);
    xtickangle(35);
    ylim([0, 1]);
    grid on;
end
