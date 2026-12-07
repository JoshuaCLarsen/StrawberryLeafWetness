% Author: Joshua Larsen
%
% Combine hourly sensor data with image-curated Dew/Dry ground truth. All
% Training, Validation, and Holdout image labels are included. For each
% sensor hour, image labels within +/- 30 minutes are majority-voted;
% ties count as wet. Hours without image labels receive 9999.

%% Load and preprocess hourly sensor data.
sensorDataFile = "sensorData.csv";
sensorData = readtable(sensorDataFile);

% The first three imported rows contain summary/header material.
sensorData = sensorData(4:end, :);

% Drop the neural-network sensor column; this is intentional.
sensorData = removevars(sensorData, "Var10");

% Parse timestamps before renaming the imported table variables.
timestamps = parseTimestampColumn(sensorData.Var1, ...
    ["yyyy-MM-dd HH:mm", "yyyy-MM-dd HH:mm:ss"], "sensor data");

varNames = [
    "Timestamp", ...
    "Econet SWEB - lwh", ...
    "Econet CART - lwh", ...
    "Econet SENSOR - lwh", ...
    "Station SWEB - lwh", ...
    "Station CART - lwh", ...
    "Grid SWEB - lwh", ...
    "Grid CART - lwh", ...
    "Field Sensors Sensors - lwh (Sans 3)" ...
    ];
sensorData = renamevars(sensorData, sensorData.Properties.VariableNames, varNames);
sensorData.Timestamp = timestamps;

%% Load and preprocess curated image ground truth.
groundTruthFile = fullfile("FullSizeImageClassifier", ...
    "curated_full_size_ground_truth.csv");
groundTruthData = readtable(groundTruthFile);

groundTruthSamplePoints = parseTimestampColumn(groundTruthData.timestamp, ...
    ["dd-MMM-yyyy HH:mm:ss", "yyyy-MM-dd HH:mm:ss"], "image ground truth");
groundTruthLabels = string(groundTruthData.human_label);
if any(~ismember(groundTruthLabels, ["Dew", "Dry"]))
    error('Ground-truth human_label values must be Dew or Dry.');
end
groundTruthWetness = strcmpi(groundTruthLabels, "Dew");

%% Add hourly human ground truth to the sensor data.
numRows = height(sensorData);
sensorData.HumanGroundTruth = repmat(9999, numRows, 1);

for rowIndex = 1:numRows
    sensorData.HumanGroundTruth(rowIndex) = convertGroundTruthToHourly( ...
        sensorData.Timestamp(rowIndex), groundTruthSamplePoints, groundTruthWetness);
end

% Save the sensor readings and hourly human ground-truth labels.
writetable(sensorData, "sensorsGroundtruthAddition.csv");

%% Local functions
function timestamps = parseTimestampColumn(values, inputFormats, description)
    if isdatetime(values)
        timestamps = values;
        return;
    end

    timestampText = string(values);
    for formatIndex = 1:numel(inputFormats)
        try
            parsed = datetime(timestampText, 'InputFormat', inputFormats(formatIndex));
            if all(~isnat(parsed))
                timestamps = parsed;
                return;
            end
        catch
            % Try the next known input format.
        end
    end

    error('Could not parse all timestamps in %s.', description);
end

function hourlyLabel = convertGroundTruthToHourly(timestamp, samplePoints, wetness)
    % Include observations exactly 30 minutes before or after the sensor hour.
    nearbySamples = abs(samplePoints - timestamp) <= minutes(30);
    if ~any(nearbySamples)
        hourlyLabel = 9999;
        return;
    end

    % Dew is 1 and Dry is 0. A 50/50 tie is classified as wet.
    hourlyLabel = double(mean(wetness(nearbySamples)) >= 0.5);
end
