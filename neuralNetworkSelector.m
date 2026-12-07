% Author: Joshua Larsen
% 
% Description: This script will attempt to generate the top tier neural
%              network based on our training data. It will train twenty
%              common neural networks. The highest five performers on the
%              validation data set will be downselected and trained from
%              scratch with the same original data set but with a higher
%              level of image augmentation. The top performer will then be
%              selected and optimized with an early stopping mechanism and
%              indefinite number of training epochs.

%% Stage 1: Define training, validation, and holdout data.
seed = sum(double(char("STRAWBERRY")));
rng(seed);

projectDirectory = fileparts(mfilename('fullpath'));
dataDirectory = fullfile(projectDirectory, 'TrainingData');
inputSize = [224 224 3];
classNames = categorical({'Dew', 'Dry'});

trainingDirectory = fullfile(dataDirectory, 'Training');
validationDirectory = fullfile(dataDirectory, 'Validation');
holdoutDirectory = fullfile(dataDirectory, 'Holdout');

trainingData = imageDatastore(trainingDirectory, ...
    'IncludeSubfolders', true, ...
    'LabelSource', 'foldernames', ...
    'ReadFcn', @readLeafImage224);
validationData = imageDatastore(validationDirectory, ...
    'IncludeSubfolders', true, ...
    'LabelSource', 'foldernames', ...
    'ReadFcn', @readLeafImage224);
holdoutData = imageDatastore(holdoutDirectory, ...
    'IncludeSubfolders', true, ...
    'LabelSource', 'foldernames', ...
    'ReadFcn', @readLeafImage224);

trainingData.Labels = categorical(trainingData.Labels, categories(classNames));
validationData.Labels = categorical(validationData.Labels, categories(classNames));
holdoutData.Labels = categorical(holdoutData.Labels, categories(classNames));

shuffle(trainingData);
shuffle(validationData);
shuffle(holdoutData);

trainingCounts = countEachLabel(trainingData);
validationCounts = countEachLabel(validationData);
holdoutCounts = countEachLabel(holdoutData);

trainingDewCount = countForLabel(trainingCounts, 'Dew');
trainingDryCount = countForLabel(trainingCounts, 'Dry');
validationDewCount = countForLabel(validationCounts, 'Dew');
validationDryCount = countForLabel(validationCounts, 'Dry');
holdoutDewCount = countForLabel(holdoutCounts, 'Dew');
holdoutDryCount = countForLabel(holdoutCounts, 'Dry');

fprintf('Training data: %d images (%d Dew, %d Dry).\n', ...
    numel(trainingData.Files), trainingDewCount, trainingDryCount);
fprintf('Validation data: %d images (%d Dew, %d Dry).\n', ...
    numel(validationData.Files), validationDewCount, validationDryCount);
fprintf('Holdout data: %d images (%d Dew, %d Dry).\n', ...
    numel(holdoutData.Files), holdoutDewCount, holdoutDryCount);

assert(countsAreBalanced(trainingCounts), ...
    'Training Dew and Dry counts must be equal.');
assert(countsAreBalanced(validationCounts), ...
    'Validation Dew and Dry counts must be equal.');
assert(countsAreBalanced(holdoutCounts), ...
    'Holdout Dew and Dry counts must be equal.');

% This is a list of series and DAG network variables.
networks = {...
    densenet201("Weights", "imagenet");...
    nasnetmobile;...
    googlenet("Weights", "imagenet");...
    xception("Weights", "imagenet");...
    shufflenet;...
    inceptionv3("Weights", "imagenet");...
    squeezenet("Weights", "imagenet");...
    inceptionresnetv2;...
    efficientnetb0("Weights", "imagenet");...
    mobilenetv2("Weights", "imagenet");...
    resnet18("Weights", "imagenet");...
    nasnetlarge;...
    resnet50("Weights", "imagenet");...
    darknet53("Weights", "imagenet");...
    googlenet('Weights', 'places365');...
    vgg19("Weights", "imagenet");...
    resnet101("Weights", "imagenet");...
    darknet19("Weights", "imagenet");...
    vgg16("Weights", "imagenet");...
    alexnet...
    };

%% Stage 2: Train all twenty initial neural networks.
networkNames = {"DenseNet-201", "NASNet-Mobile", "GoogLeNet", ...
    "Xception", "ShuffleNet", "Inception-v3", "SqueezeNet", ...
    "Inception-ResNet-v2", "EfficientNet-b0", "MobileNet-v2", ...
    "ResNet-18", "NASNet-Large", "ResNet-50", "DarkNet-53", ...
    "Places365-GoogLeNet", "VGG-19", "ResNet-101", "DarkNet-19", ...
    "VGG-16", "AlexNet"};

assert(numel(networkNames) == numel(networks), ...
    'Each network must have a corresponding name.');

initialImageAugmenter = imageDataAugmenter(...
    'RandXReflection', true,...
    'RandYReflection', true);

initialResults = table('Size', [0 5], ...
    'VariableTypes', ["string", "double", "double", "double", "string"], ...
    'VariableNames', {'Network', 'ValidationAccuracy', ...
    'HoldoutAccuracy', 'Epochs', 'Status'});

outputDirectory = fullfile(projectDirectory, 'NetworkResults');
if ~exist(outputDirectory, 'dir')
    mkdir(outputDirectory);
end

for networkIndex = 1:numel(networks)
    networkName = networkNames{networkIndex};
    safeNetworkName = regexprep(networkName, '[^a-zA-Z0-9_-]', '_');

    try
        rng(seed);

        modelInputSize = getNetworkInputSize(networkName);
        initialTrainingData = augmentedImageDatastore(modelInputSize, trainingData, ...
            'DataAugmentation', initialImageAugmenter);
        modelValidationData = augmentedImageDatastore(modelInputSize, validationData);

        initialSearch = trainingOptions(...
            'adam', ...
            'Plots', 'none', ...
            'MaxEpochs', 10, ...
            'MiniBatchSize', 16, ...
            'Shuffle', 'every-epoch', ...
            'InitialLearnRate', 0.001, ...
            'GradientDecayFactor', 0.9, ...
            'SquaredGradientDecayFactor', 0.999, ...
            'Epsilon', 1e-8, ...
            'L2Regularization', 1e-5, ...
            'BatchNormalizationStatistics', 'population', ...
            'ValidationData', modelValidationData, ...
            'ValidationFrequency', 20, ...
            'ValidationPatience', 10,...
            'ExecutionEnvironment', 'gpu', ...
            'OutputNetwork', 'best-validation');

        networkForTraining = replaceNetworkInputAndClassificationLayers(...
            networks{networkIndex}, modelInputSize, 2);
        [trainedNetwork, trainingInfo] = trainNetwork(initialTrainingData, ...
            networkForTraining, initialSearch);

        validationPredictions = classify(trainedNetwork, modelValidationData);
        validationAccuracy = 100 * mean(string(validationPredictions) == string(validationData.Labels));
        holdoutAccuracy = NaN; % Holdout is reserved for the final selected model.

        epochsUsed = getEpochsUsed(trainingInfo, numel(trainingData.Files), 32, initialSearch.MaxEpochs);

        networkFile = fullfile(outputDirectory, safeNetworkName + ".mat");
        metadata = struct(...
            'NetworkName', networkName, ...
            'ValidationAccuracy', validationAccuracy, ...
            'HoldoutAccuracy', holdoutAccuracy, ...
            'Epochs', epochsUsed, ...
            'Seed', seed, ...
            'Classes', {categories(classNames)}, ...
            'TrainingOptions', initialSearch);
        save(networkFile, 'trainedNetwork', 'metadata', 'trainingInfo', '-v7.3');

        initialResults = [initialResults; {networkName, validationAccuracy, ...
            holdoutAccuracy, epochsUsed, "Succeeded"}];
        fprintf('Stage 2 complete: %s - Validation %.2f%%, Holdout %.2f%%, Epochs %d.\n', ...
            networkName, validationAccuracy, holdoutAccuracy, epochsUsed);

    catch trainingError
        errorMessage = trainingError.message;
        logFile = fullfile(outputDirectory, safeNetworkName + "_error.log");
        fid = fopen(logFile, 'w');
        if fid ~= -1
            fprintf(fid, 'Network: %s\nTime: %s\nError: %s\nIdentifier: %s\n', ...
                networkName, datestr(now), errorMessage, trainingError.identifier);
            fprintf(fid, 'Stack:\n%s\n', getFormattedErrorStack(trainingError));
            fclose(fid);
        end

        initialResults = [initialResults; {networkName, NaN, NaN, NaN, ...
            "Failed: " + trainingError.identifier}];
        fprintf('Stage 2 failed: %s - %s\n', networkName, errorMessage);
    end
end

initialResults = sortrows(initialResults, {'ValidationAccuracy', 'Epochs'}, ...
    {'descend', 'ascend'});
writetable(initialResults, fullfile(outputDirectory, 'initial_network_results.csv'));
save(fullfile(outputDirectory, 'initial_network_results.mat'), 'initialResults', '-v7.3');

%% Stage 3: Train the five manually selected downselection networks
stage3ImageAugmenter = imageDataAugmenter(...
    'RandXReflection', true, ...
    'RandYReflection', true, ...
    'RandXScale', [0.8 1.1], ...
    'RandYScale', [0.8 1.1], ...
    'RandRotation', [-180 180], ...
    'RandXTranslation', [-23 23], ...
    'RandYTranslation', [-23 23]);

topFiveNetworks = table(["ResNet-18"; "NASNet-Mobile"; "ResNet-50"; ...
    "GoogLeNet"; "ShuffleNet"], ...
    'VariableNames', {'Network'});
topFiveCount = height(topFiveNetworks);

stage3Results = table('Size', [0 5], ...
    'VariableTypes', ["string", "double", "double", "double", "string"], ...
    'VariableNames', {'Network', 'ValidationAccuracy', ...
    'HoldoutAccuracy', 'Epochs', 'Status'});

fprintf('Stage 3 training %d manually selected networks.\n', topFiveCount);
for topIndex = 1:topFiveCount
    networkName = topFiveNetworks.Network(topIndex);
    networkIndex = find(strcmp(string(networkNames), string(networkName)), 1);
    if isempty(networkIndex)
        continue;
    end

    safeNetworkName = regexprep(networkName, '[^a-zA-Z0-9_-]', '_');
    stage3SafeName = "Stage3_" + safeNetworkName;

    try
        rng(seed);

        modelInputSize = getNetworkInputSize(networkName);
        stage3TrainingData = augmentedImageDatastore(modelInputSize, trainingData, ...
            'DataAugmentation', stage3ImageAugmenter);
        modelValidationData = augmentedImageDatastore(modelInputSize, validationData);

        % NOTE: This retrains the original architecture/pretrained weights.
        % A uniform reset-to-random-weights implementation is an open
        % requirement because it varies across MATLAB network constructors.
        stage3Options = trainingOptions(...
            'adam', ...
            'Plots', 'none', ...
            'MaxEpochs', 100, ...
            'MiniBatchSize', 16, ...
            'Shuffle', 'every-epoch', ...
            'InitialLearnRate', 0.001, ...
            'GradientDecayFactor', 0.9, ...
            'SquaredGradientDecayFactor', 0.999, ...
            'Epsilon', 1e-8, ...
            'L2Regularization', 1e-5, ...
            'BatchNormalizationStatistics', 'population', ...
            'ValidationData', modelValidationData, ...
            'ValidationFrequency', 20, ...
            'ValidationPatience', 20, ...
            'ExecutionEnvironment', 'gpu',...
            'OutputNetwork', 'best-validation');

        networkForTraining = replaceNetworkInputAndClassificationLayers(...
            networks{networkIndex}, modelInputSize, 2);
        [trainedNetwork, trainingInfo] = trainNetwork(stage3TrainingData, ...
            networkForTraining, stage3Options);

        validationPredictions = classify(trainedNetwork, modelValidationData);
        validationAccuracy = 100 * mean(string(validationPredictions) == string(validationData.Labels));
        holdoutAccuracy = NaN; % Holdout is reserved for the final selected model.

        epochsUsed = getEpochsUsed(trainingInfo, numel(trainingData.Files), 32, stage3Options.MaxEpochs);

        networkFile = fullfile(outputDirectory, stage3SafeName + ".mat");
        metadata = struct(...
            'NetworkName', networkName, ...
            'Stage', 3, ...
            'ValidationAccuracy', validationAccuracy, ...
            'HoldoutAccuracy', holdoutAccuracy, ...
            'Epochs', epochsUsed, ...
            'Seed', seed, ...
            'Classes', {categories(classNames)}, ...
            'TrainingOptions', stage3Options);
        save(networkFile, 'trainedNetwork', 'metadata', 'trainingInfo', '-v7.3');

        stage3Results = [stage3Results; {networkName, validationAccuracy, ...
            holdoutAccuracy, epochsUsed, "Succeeded"}];
        fprintf('Stage 3 complete: %s - Validation %.2f%%, Holdout %.2f%%, Epochs %d.\n', ...
            networkName, validationAccuracy, holdoutAccuracy, epochsUsed);

    catch trainingError
        errorMessage = trainingError.message;
        logFile = fullfile(outputDirectory, stage3SafeName + "_error.log");
        fid = fopen(logFile, 'w');
        if fid ~= -1
            fprintf(fid, 'Network: %s\nTime: %s\nError: %s\nIdentifier: %s\n', ...
                networkName, datestr(now), errorMessage, trainingError.identifier);
            fprintf(fid, 'Stack:\n%s\n', getFormattedErrorStack(trainingError));
            fclose(fid);
        end

        stage3Results = [stage3Results; {networkName, NaN, NaN, NaN, ...
            "Failed: " + trainingError.identifier}];
        fprintf('Stage 3 failed: %s - %s\n', networkName, errorMessage);
    end
end

stage3Results = sortrows(stage3Results, {'ValidationAccuracy', 'Epochs'}, ...
    {'descend', 'ascend'});
writetable(stage3Results, fullfile(outputDirectory, 'stage3_network_results.csv'));
save(fullfile(outputDirectory, 'stage3_network_results.mat'), 'stage3Results', '-v7.3');


%% Stage 4: Train a fresh model for the manually selected winner
bestNetworkName = "ResNet-50";
bestNetworkIndex = find(strcmp(string(networkNames), string(bestNetworkName)), 1);
if isempty(bestNetworkIndex)
    error('Could not map the manually selected Stage 4 winner to a network architecture.');
end

safeNetworkName = regexprep(bestNetworkName, '[^a-zA-Z0-9_-]', '_');
stage4SafeName = "Stage4_" + safeNetworkName;

try
    rng(seed);

    modelInputSize = getNetworkInputSize(bestNetworkName);
    stage4TrainingData = augmentedImageDatastore(modelInputSize, trainingData, ...
        'DataAugmentation', stage3ImageAugmenter);
    modelValidationData = augmentedImageDatastore(modelInputSize, validationData);
    modelHoldoutData = augmentedImageDatastore(modelInputSize, holdoutData);

    stage4Options = trainingOptions(...
        'adam', ...
        'Plots', 'training-progress', ...
        'MaxEpochs', 1e6, ...
        'MiniBatchSize', 16, ...
        'Shuffle', 'every-epoch', ...
        'InitialLearnRate', 0.001, ...
        'GradientDecayFactor', 0.9, ...
        'SquaredGradientDecayFactor', 0.999, ...
        'Epsilon', 1e-8, ...
        'L2Regularization', 1e-5, ...
        'BatchNormalizationStatistics', 'population', ...
        'ValidationData', modelValidationData, ...
        'ValidationFrequency', 20, ...
        'ValidationPatience', 100, ...
        'ExecutionEnvironment', 'gpu', ...
        'OutputNetwork', 'best-validation');

    bestNetworkForTraining = replaceNetworkInputAndClassificationLayers(...
        networks{bestNetworkIndex}, modelInputSize, 2);
    [finalNetwork, trainingInfo] = trainNetwork(stage4TrainingData, ...
        bestNetworkForTraining, stage4Options);

    validationPredictions = classify(finalNetwork, modelValidationData);
    holdoutPredictions = classify(finalNetwork, modelHoldoutData);
    validationAccuracy = 100 * mean(string(validationPredictions) == string(validationData.Labels));
    holdoutAccuracy = 100 * mean(string(holdoutPredictions) == string(holdoutData.Labels));
    epochsUsed = getEpochsUsed(trainingInfo, numel(trainingData.Files), 64, stage4Options.MaxEpochs);

    finalNetworkFile = fullfile(outputDirectory, stage4SafeName + ".mat");
    finalMetadata = struct(...
        'NetworkName', bestNetworkName, ...
        'Stage', 4, ...
        'ValidationAccuracy', validationAccuracy, ...
        'HoldoutAccuracy', holdoutAccuracy, ...
        'Epochs', epochsUsed, ...
        'Seed', seed, ...
        'Classes', {categories(classNames)}, ...
        'TrainingOptions', stage4Options);

    save(finalNetworkFile, 'finalNetwork', 'finalMetadata', 'trainingInfo', '-v7.3');
    writematrix([validationAccuracy holdoutAccuracy epochsUsed], ...
        fullfile(outputDirectory, 'stage4_final_metrics.csv'));

    stage4Result = table(bestNetworkName, validationAccuracy, holdoutAccuracy, ...
        epochsUsed, "Succeeded", ...
        'VariableNames', {'Network', 'ValidationAccuracy', ...
        'HoldoutAccuracy', 'Epochs', 'Status'});
    save(fullfile(outputDirectory, 'stage4_network_results.mat'), ...
        'stage4Result', '-v7.3');

    fprintf('Stage 4 complete: %s - Validation %.2f%%, Holdout %.2f%%, Epochs %d.\n', ...
        bestNetworkName, validationAccuracy, holdoutAccuracy, epochsUsed);

catch trainingError
    errorMessage = trainingError.message;
    logFile = fullfile(outputDirectory, stage4SafeName + "_error.log");
    fid = fopen(logFile, 'w');
    if fid ~= -1
        fprintf(fid, 'Network: %s\nTime: %s\nError: %s\nIdentifier: %s\n', ...
            bestNetworkName, datestr(now), errorMessage, trainingError.identifier);
        fprintf(fid, 'Stack:\n%s\n', getFormattedErrorStack(trainingError));
        fclose(fid);
    end

    stage4Result = table(bestNetworkName, NaN, NaN, NaN, ...
        "Failed: " + trainingError.identifier, ...
        'VariableNames', {'Network', 'ValidationAccuracy', ...
        'HoldoutAccuracy', 'Epochs', 'Status'});
    save(fullfile(outputDirectory, 'stage4_network_results.mat'), ...
        'stage4Result', '-v7.3');

    fprintf('Stage 4 failed: %s - %s\n', bestNetworkName, errorMessage);
end

function image = readLeafImage224(filename)
    image = im2double(imread(filename));

    if size(image, 3) == 1
        image = repmat(image, [1 1 3]);
    elseif size(image, 3) == 4
        image = image(:, :, 1:3);
    end

    image = imresize(image, [224 224]);
end

function count = countForLabel(countTable, labelName)
    row = strcmp(string(countTable.Label), string(labelName));
    if any(row)
        count = double(countTable.Count(row));
    else
        count = 0;
    end
end

function balanced = countsAreBalanced(countTable)
    dewCount = countForLabel(countTable, 'Dew');
    dryCount = countForLabel(countTable, 'Dry');
    balanced = (dewCount == dryCount) && (dewCount > 0);
end

function formattedStack = getFormattedErrorStack(trainingError)
    formattedStack = char(trainingError.getReport('extended', 'hyperlinks', 'off'));

    if isprop(trainingError, 'stack') && ~isempty(trainingError.stack)
        formattedStack = [formattedStack, sprintf('  %s (line %d)\n', ...
            trainingError.stack(1).name, trainingError.stack(1).line)];
        for stackIndex = 2:numel(trainingError.stack)
            formattedStack = [formattedStack, sprintf('  %s (line %d)\n', ...
                trainingError.stack(stackIndex).name, trainingError.stack(stackIndex).line)];
        end
    end
end

function epochsUsed = getEpochsUsed(trainingInfo, trainingImageCount, miniBatchSize, maxEpochs)
    if isfield(trainingInfo, 'Iteration') && ~isempty(trainingInfo.Iteration)
        iterationsPerEpoch = ceil(trainingImageCount / miniBatchSize);
        epochsUsed = ceil(max(trainingInfo.Iteration) / iterationsPerEpoch);
    else
        epochsUsed = maxEpochs;
    end
end

function networkOut = replaceNetworkInputAndClassificationLayers(networkIn, inputSize, numClasses)
    lgraph = layerGraph(networkIn);
    layers = lgraph.Layers;

    inputIndex = find(arrayfun(@(layer) ...
        isa(layer, 'nnet.cnn.layer.ImageInputLayer'), layers), 1);
    if isempty(inputIndex)
        error('The network does not contain an image input layer.');
    end

    oldInputName = layers(inputIndex).Name;
    oldInput = layers(inputIndex);

    if isprop(oldInput, 'Normalization')
        normalization = oldInput.Normalization;
    else
        normalization = 'zerocenter';
    end

    newInput = imageInputLayer(inputSize, ...
        'Name', oldInputName, ...
        'Normalization', normalization);

    for propertyName = {'Mean', 'StandardDeviation', 'Min', 'Max', 'Scale', 'Offset'}
        if isprop(oldInput, propertyName{1}) && isprop(newInput, propertyName{1})
            propertyValue = oldInput.(propertyName{1});
            if ~isempty(propertyValue)
                newInput.(propertyName{1}) = propertyValue;
            end
        end
    end
    lgraph = replaceLayer(lgraph, oldInputName, newInput);

    classificationIndex = find(arrayfun(@(layer) ...
        isa(layer, 'nnet.cnn.layer.ClassificationOutputLayer'), layers), 1, 'last');
    if isempty(classificationIndex)
        error('The network does not contain a classification output layer.');
    end

    oldClassName = layers(classificationIndex).Name;
    outputConnections = lgraph.Connections(...
        strcmp(string(lgraph.Connections.Destination), string(oldClassName)), :);
    if isempty(outputConnections)
        error('Could not find the input connection to the classification output layer.');
    end

    oldLearnableName = outputConnections.Source{1};
    oldLearnableLayer = findLayer(lgraph, oldLearnableName);

    if isa(oldLearnableLayer, 'nnet.cnn.layer.FullyConnectedLayer')
        newFullyConnected = initializeReplacementFullyConnected(...
            oldLearnableLayer, oldLearnableName, numClasses);
        lgraph = replaceLayer(lgraph, oldLearnableName, newFullyConnected);
        lgraph = replaceLayer(lgraph, oldClassName, classificationLayer('Name', oldClassName));
    elseif isa(oldLearnableLayer, 'nnet.cnn.layer.SoftmaxLayer')
        incomingConnections = lgraph.Connections(...
            strcmp(string(lgraph.Connections.Destination), string(oldLearnableName)), :);
        if ~isempty(incomingConnections)
            predecessorName = incomingConnections.Source{1};
            predecessorLayer = findLayer(lgraph, predecessorName);

            if isa(predecessorLayer, 'nnet.cnn.layer.FullyConnectedLayer')
                newFullyConnected = initializeReplacementFullyConnected(...
                    predecessorLayer, predecessorName, numClasses);
                lgraph = replaceLayer(lgraph, predecessorName, newFullyConnected);
            end
        end

        lgraph = removeLayers(lgraph, oldClassName);
        lgraph = replaceLayer(lgraph, oldLearnableName, classificationLayer('Name', oldLearnableName));
    else
        incomingConnections = lgraph.Connections(...
            strcmp(string(lgraph.Connections.Destination), string(oldLearnableName)), :);
        if isempty(incomingConnections)
            error('Could not find the input connection to the final network output.');
        end

        predecessorName = incomingConnections.Source{1};
        lgraph = removeLayers(lgraph, {oldLearnableName, oldClassName});

        newFullyConnected = initializeReplacementFullyConnected(...
            oldLearnableLayer, 'leaf_classifier_fc', numClasses);
        newClassification = classificationLayer('Name', 'leaf_classifier_output');

        lgraph = addLayers(lgraph, [newFullyConnected; newClassification]);
        lgraph = connectLayers(lgraph, predecessorName, 'leaf_classifier_fc');
        lgraph = connectLayers(lgraph, 'leaf_classifier_fc', 'leaf_classifier_output');
    end

    % trainNetwork expects a layer array or layerGraph. Keep the modified
    % graph instead of assembling it into a network object here.
    networkOut = lgraph;
end

function newFullyConnected = initializeReplacementFullyConnected(oldFullyConnected, layerName, numClasses)
    inputSize = 1;
    if isprop(oldFullyConnected, 'InputSize') && ~isempty(oldFullyConnected.InputSize)
        inputSize = oldFullyConnected.InputSize;
    end

    newFullyConnected = fullyConnectedLayer(numClasses, ...
        'Name', layerName, ...
        'WeightLearnRateFactor', 1, ...
        'BiasLearnRateFactor', 1);

    weightScale = 1 / max(sqrt(double(inputSize)), 1);
    newFullyConnected.Weights = randn([numClasses inputSize], 'single') * weightScale;
    newFullyConnected.Bias = zeros([numClasses 1], 'single');
end

function modelInputSize = getNetworkInputSize(networkName)
    networkName = string(networkName);
    if networkName == "Xception" || networkName == "Inception-v3"
        modelInputSize = [299 299 3];
    elseif networkName == "NASNet-Large"
        modelInputSize = [331 331 3];
    elseif networkName == "DarkNet-53" || networkName == "DarkNet-19"
        modelInputSize = [256 256 3];
    elseif networkName == "AlexNet"
        modelInputSize = [227 227 3];
    elseif networkName == "SqueezeNet"
        modelInputSize = [227 227 3];
    else
        modelInputSize = [224 224 3];
    end
end

function layerOut = findLayer(lgraph, layerName)
    layerIndex = find(arrayfun(@(layer) strcmp(layer.Name, layerName), lgraph.Layers), 1);
    if isempty(layerIndex)
        error('Could not find layer %s in the network.', layerName);
    end
    layerOut = lgraph.Layers(layerIndex);
end
