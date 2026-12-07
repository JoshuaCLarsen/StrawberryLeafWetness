% Author: Joshua Larsen
%
% Description: This script will train four neural networks 
%              ResNet50
%              VGG-19
%              DarkNet53
%              EfficientNet-B0
%              All with their imagenet weights. The performance metrics
%              tracked at the end of the training will be the Accuracy,
%              Precision, Recall, and F1 score.


% Train the architectures separately because their input sizes and network
% structures differ.
networkNames = ["resnet50", "vgg19", "darknet53", "efficientnetb0"];
numberOfNetworks = numel(networkNames);

% Prepare the image data stores
scriptDirectory = fileparts(mfilename('fullpath'));
dataDirectory = fullfile(scriptDirectory, 'CuratedFullSizeImages');
trainingDirectory = fullfile(dataDirectory, 'Training');
validationDirectory = fullfile(dataDirectory, 'Validation');
holdoutDirectory = fullfile(dataDirectory, 'Holdout');

trainingData = imageDatastore(trainingDirectory, ...
    'IncludeSubfolders', true, ...
    'LabelSource', 'foldernames', ...
    'ReadFcn', @imread);
%trainingData = subset(trainingData, 1:726); % Force balance this net
validationData = imageDatastore(validationDirectory, ...
    'IncludeSubfolders', true, ...
    'LabelSource', 'foldernames', ...
    'ReadFcn', @imread);
%validationData = subset(validationData, 1:156); % Force balance this net
holdoutData = imageDatastore(holdoutDirectory, ...
    'IncludeSubfolders', true, ...
    'LabelSource', 'foldernames', ...
    'ReadFcn', @imread);
%holdoutData = subset(holdoutData, 1:156); % Force balance this net

% Keep a consistent, explicit label order across all three data sets.
classNames = {'Dew', 'Dry'};
trainingData.Labels = categorical(cellstr(trainingData.Labels), classNames);
validationData.Labels = categorical(cellstr(validationData.Labels), classNames);
holdoutData.Labels = categorical(cellstr(holdoutData.Labels), classNames);
if isempty(trainingData.Files) || isempty(validationData.Files) || isempty(holdoutData.Files)
    error('Training, validation, and holdout folders must each contain images.');
end
for dataLabels = {trainingData.Labels, validationData.Labels, holdoutData.Labels}
    if ~all(ismember(classNames, categories(dataLabels{1}))) || any(countcats(dataLabels{1}) == 0)
        error('Each data split must contain at least one image from both Dew and Dry.');
    end
end
disp('Image counts by split and class:');
disp(array2table(...
    [countcats(trainingData.Labels), countcats(validationData.Labels), countcats(holdoutData.Labels)], ...
    'RowNames', classNames, 'VariableNames', {'Training', 'Validation', 'Holdout'}));

% Inverse-frequency weights computed only from the training split. This
% gives each class equal total weight in the loss, regardless of how many
% images it contributes. The order follows classNames: Dew, then Dry.
trainingClassCounts = countcats(trainingData.Labels);
if any(trainingClassCounts == 0)
    error('Both classes must have training examples to compute class weights.');
end
classWeights = numel(trainingData.Labels) ./ ...
    (numel(classNames) .* trainingClassCounts');
fprintf('Training class counts (Dew, Dry): %d, %d\n', trainingClassCounts(1), trainingClassCounts(2));
fprintf('Inverse-frequency loss weights (Dew, Dry): %.4f, %.4f\n', classWeights(1), classWeights(2));

% Prepare the image data augmenter
imageAugmentationScheme = imageDataAugmenter(...
    'RandXReflection', true, ...
    'RandYReflection', true, ...
    'RandXScale', [0.8 1.1], ...
    'RandYScale', [0.8 1.1], ...
    'RandRotation', [-180 180], ...
    'RandXTranslation', [-23 23], ...
    'RandYTranslation', [-23 23]...
    );


% Training settings. These are reasonable starting values and may need
% tuning based on validation performance and available hardware.
miniBatchSize = 32;
maximumEpochs = 15;
initialLearnRate = 1e-4;
validationPatience = 5;
modelDirectory = fullfile(scriptDirectory, 'TrainedModels');
if ~isfolder(modelDirectory)
    mkdir(modelDirectory);
end

metrics = table('Size', [numberOfNetworks, 6], ...
    'VariableTypes', {'string', 'double', 'double', 'double', 'double', 'double'}, ...
    'VariableNames', {'Network', 'Accuracy', 'PrecisionDew', 'RecallDew', 'F1Dew', 'F1Macro'});

for networkIndex = 1:numberOfNetworks
    networkName = networkNames(networkIndex);
    fprintf('\nPreparing %s...\n', networkName);

    net = imagePretrainedNetwork(networkName, ...
        'Weights', 'pretrained', 'NumClasses', numel(classNames));
    inputSize = net.Layers(1).InputSize;

    trainingAugmentedData = augmentedImageDatastore(inputSize(1:2), trainingData, ...
        'DataAugmentation', imageAugmentationScheme, ...
        'ColorPreprocessing', 'gray2rgb');
    validationAugmentedData = augmentedImageDatastore(inputSize(1:2), validationData, ...
        'ColorPreprocessing', 'gray2rgb');
    holdoutAugmentedData = augmentedImageDatastore(inputSize(1:2), holdoutData, ...
        'ColorPreprocessing', 'gray2rgb');

    validationFrequency = max(1, floor(numel(trainingData.Files) / miniBatchSize));
    options = trainingOptions('adam', ...
        'InitialLearnRate', initialLearnRate, ...
        'MaxEpochs', maximumEpochs, ...
        'MiniBatchSize', miniBatchSize, ...
        'Shuffle', 'every-epoch', ...
        'ValidationData', validationAugmentedData, ...
        'ValidationFrequency', validationFrequency, ...
        'ValidationPatience', validationPatience, ...
        'Metrics', 'fscore', ...
        'Plots', 'training-progress', ...
        'Verbose', false, ...
        'ExecutionEnvironment', 'auto');

    fprintf('Training %s (%d x %d input)...\n', networkName, inputSize(1), inputSize(2));
    weightedCrossEntropy = dlaccelerate(@(Y, T) crossentropy(...
        Y, T, classWeights, 'WeightsFormat', 'UC'));
    trainedNet = trainnet(trainingAugmentedData, net, weightedCrossEntropy, options);

    % Evaluate the untouched holdout split only after training is complete.
    scores = minibatchpredict(trainedNet, holdoutAugmentedData, ...
        'MiniBatchSize', miniBatchSize, 'ExecutionEnvironment', 'auto');
    predictedLabels = scores2label(scores, classNames);
    predictedLabels = categorical(predictedLabels, classNames);
    trueLabels = holdoutData.Labels;
    confusion = confusionmat(trueLabels, predictedLabels, ...
        'Order', categorical(classNames, classNames));

    dewIndex = find(strcmp(classNames, 'Dew'), 1);
    truePositive = confusion(dewIndex, dewIndex);
    falsePositive = sum(confusion(:, dewIndex)) - truePositive;
    falseNegative = sum(confusion(dewIndex, :)) - truePositive;
    precisionDew = truePositive / max(truePositive + falsePositive, 1);
    recallDew = truePositive / max(truePositive + falseNegative, 1);
    f1Dew = 2 * precisionDew * recallDew / max(precisionDew + recallDew, eps);
    perClassF1 = zeros(1, numel(classNames));
    for classIndex = 1:numel(classNames)
        classTP = confusion(classIndex, classIndex);
        classFP = sum(confusion(:, classIndex)) - classTP;
        classFN = sum(confusion(classIndex, :)) - classTP;
        classPrecision = classTP / max(classTP + classFP, 1);
        classRecall = classTP / max(classTP + classFN, 1);
        perClassF1(classIndex) = 2 * classPrecision * classRecall / ...
            max(classPrecision + classRecall, eps);
    end
    accuracy = sum(diag(confusion)) / max(sum(confusion(:)), 1);
    metrics.Network(networkIndex) = networkName;
    metrics.Accuracy(networkIndex) = accuracy;
    metrics.PrecisionDew(networkIndex) = precisionDew;
    metrics.RecallDew(networkIndex) = recallDew;
    metrics.F1Dew(networkIndex) = f1Dew;
    metrics.F1Macro(networkIndex) = mean(perClassF1);

    modelPath = fullfile(modelDirectory, networkName + "_wetDry.mat");
    save(modelPath, 'trainedNet', 'classNames', 'inputSize', 'networkName', ...
        'confusion', 'options', 'trainingClassCounts', 'classWeights', '-v7.3');
    fprintf('%s holdout confusion matrix (rows=true, columns=predicted; Dew, Dry):\n', networkName);
    disp(array2table(confusion, 'RowNames', classNames, 'VariableNames', classNames));
end

metricsPath = fullfile(modelDirectory, 'holdoutMetrics.csv');
writetable(metrics, metricsPath);
save(fullfile(modelDirectory, 'holdoutMetrics.mat'), 'metrics', 'classNames');
disp('Holdout metrics (Dew is treated as the positive class):');
disp(metrics);
fprintf('Saved trained models and holdout metrics in %s\n', modelDirectory);
