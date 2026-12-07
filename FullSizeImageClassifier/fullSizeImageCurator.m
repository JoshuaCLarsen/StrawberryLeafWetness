% Author: Joshua Larsen
%
% Description: This script will load the original full size image data set
%              and present them to a human reviewer. The image data set
%              will be randomized. The human reviewer will click the left
%              arrow key if the image was "wet", or any visible wetness was
%              found within the image. The human reviewer will click the
%              right arrow key if the image was "dry". They will click down
%              if they wish to remove the image from the data set being
%              collected.

clear; clc; close all;
imageLocations = "F:\Strawberry_Photobox\Raw_Photobox";
rawImages = imageDatastore(imageLocations, "FileExtensions", ".jpg");

rng(42);
sequenceToGradeImages = randperm(numel(rawImages.Files));

dewCoveredImages = [];
dryCompletelyImages = [];

previewWindow = figure('WindowState', 'maximized');
for iImage = sequenceToGradeImages
    % Preview image to the user
    imageData = readimage(rawImages, iImage);
    imshow(imageData); % Minimize external data shown to user.

    % Get the user input
    w = waitforbuttonpress;
    if w == 1
        keyPressed = get(previewWindow, 'CurrentKey');
    end
    switch keyPressed
        case 'rightarrow'
            fprintf('User selected a dry images.\n')
            dryCompletelyImages(end + 1) = iImage; %#ok<SAGROW>
        case 'leftarrow'
            fprintf('User selected a wet images.\n')
            dewCoveredImages(end + 1) = iImage; %#ok<SAGROW>
    end
end

% Get the image data store information, copy those images to the new
% locations, ready for training on a neural network in the other function.
% Store the curated set beside (not inside) the raw image directory so a
% future run of imageDatastore does not accidentally include the output.
curatedImageDirectory = fullfile(pwd, "CuratedFullSizeImages");
splitNames = ["Training", "Validation", "Holdout"];
labelNames = ["Dew", "Dry"];
labelImageIndices = {dewCoveredImages, dryCompletelyImages};
save("labelImageIndices.mat", "labelImageIndices");
splitRatios = [0.70, 0.15, 0.15];

close(previewWindow);

% Ensure each image was classified once at most.
classifiedImageIndices = [dewCoveredImages, dryCompletelyImages];
if numel(unique(classifiedImageIndices)) ~= numel(classifiedImageIndices)
    error('An image was assigned to more than one label.');
end

for iSplit = 1:numel(splitNames)
    for iLabel = 1:numel(labelNames)
        outputDirectory = fullfile(curatedImageDirectory, splitNames(iSplit), labelNames(iLabel));
        if ~isfolder(outputDirectory)
            mkdir(outputDirectory);
        end
    end
end

for iLabel = 1:numel(labelNames)
    imageIndices = labelImageIndices{iLabel};
    imageIndices = imageIndices(randperm(numel(imageIndices)));
    numberOfImages = numel(imageIndices);

    % Round training and validation counts; assign the remainder to holdout
    % so every curated image is copied exactly once.
    numberTraining = round(splitRatios(1) * numberOfImages);
    numberValidation = round(splitRatios(2) * numberOfImages);
    numberHoldout = numberOfImages - numberTraining - numberValidation;
    if numberHoldout < 0
        error('Split rounding produced a negative holdout count.');
    end
    splitCounts = [numberTraining, numberValidation, numberHoldout];

    firstImage = 1;
    for iSplit = 1:numel(splitNames)
        lastImage = firstImage + splitCounts(iSplit) - 1;
        selectedIndices = imageIndices(firstImage:lastImage);
        outputDirectory = fullfile(curatedImageDirectory, splitNames(iSplit), labelNames(iLabel));
        for imageIndex = selectedIndices
            [~, baseName, extension] = fileparts(rawImages.Files{imageIndex});
            destinationFile = fullfile(outputDirectory, [baseName, extension]);
            copyfile(rawImages.Files{imageIndex}, destinationFile);
        end
        firstImage = lastImage + 1;
    end
end
