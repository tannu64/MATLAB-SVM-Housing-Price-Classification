function [X, y, feature_names] = data_loader(data_path)
%DATA_LOADER Load Boston Housing dataset and convert to classification
%
% Purpose: Load housing.csv, extract features, convert target to 3 price classes
%
% Inputs:
%   data_path - string, path to housing.csv file (default: 'housing.csv')
%
% Outputs:
%   X - double matrix [n_samples x 13], feature matrix (13 features)
%   y - double vector [n_samples x 1], class labels (0=Low, 1=Medium, 2=High)
%   feature_names - cell array, names of 13 features
%
% Features (13 total):
%   1. CRIM - per capita crime rate by town
%   2. ZN - proportion of residential land zoned for lots over 25,000 sq.ft
%   3. INDUS - proportion of non-retail business acres per town
%   4. CHAS - Charles River dummy variable (1 if bounds river, 0 otherwise)
%   5. NOX - nitric oxides concentration (parts per 10 million)
%   6. RM - average number of rooms per dwelling
%   7. AGE - proportion of owner-occupied units built prior to 1940
%   8. DIS - weighted distances to five Boston employment centers
%   9. RAD - index of accessibility to radial highways
%   10. TAX - full-value property-tax rate per $10,000
%   11. PTRATIO - pupil-teacher ratio by town
%   12. B - 1000(Bk - 0.63)^2 where Bk is proportion of blacks by town
%   13. LSTAT - % lower status of the population
%
% Target (MEDV): Median value of owner-occupied homes in $1000s
%
% Price Class Definitions:
%   Class 0 (Low): $5-17k (Bottom 33%)
%   Class 1 (Medium): $17-25k (Middle 33%)
%   Class 2 (High): $25-50k (Top 33%)
%
% Author: Housing Classification Project
% Date: 2025

    if nargin < 1
        data_path = 'housing.csv';
    end
    
    % Load CSV data using textscan (MATLAB 2019a compatible)
    data = load_housing_data(data_path);
    
    % Extract features (columns 1-13) and target (column 14)
    X = data(:, 1:13);
    medv_values = data(:, 14);
    
    % Convert MEDV to 3-class classification using percentiles
    y = create_price_classes(medv_values);
    
    % Define feature names
    feature_names = get_feature_names();
    
    % Handle missing values (check for NaN)
    [X, y] = handle_missing_values(X, y);
    
    % Display data summary
    display_data_summary(X, y, medv_values);
    
    fprintf('Data loading completed: %d samples, %d features, %d classes\n', ...
            size(X,1), size(X,2), length(unique(y)));
end

function data = load_housing_data(data_path)
%LOAD_HOUSING_DATA Load CSV data using textscan for MATLAB 2019a compatibility
    fid = fopen(data_path, 'r');
    if fid == -1
        error('Cannot open file: %s', data_path);
    end
    
    % Format: 14 double columns (space-separated)
    formatSpec = repmat('%f', 1, 14);
    dataArray = textscan(fid, formatSpec, 'Delimiter', ' ', 'MultipleDelimsAsOne', true);
    fclose(fid);
    
    % Convert cell array to matrix
    data = [dataArray{:}];
end

function y = create_price_classes(medv_values)
%CREATE_PRICE_CLASSES Convert MEDV to 3 price classes using percentiles
    % Calculate 33rd and 67th percentiles for equal class distribution
    p33 = prctile(medv_values, 33.33);
    p67 = prctile(medv_values, 66.67);
    
    % Create class labels
    y = zeros(size(medv_values));
    y(medv_values <= p33) = 0;    % Low: Bottom 33%
    y(medv_values > p33 & medv_values <= p67) = 1;    % Medium: Middle 33%
    y(medv_values > p67) = 2;     % High: Top 33%
    
    fprintf('Price class thresholds: Low ≤ %.1f, Medium %.1f-%.1f, High > %.1f\n', ...
            p33, p33, p67, p67);
end

function feature_names = get_feature_names()
%GET_FEATURE_NAMES Return standardized feature names
    feature_names = {'CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', ...
                    'AGE', 'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT'};
end

function [X_clean, y_clean] = handle_missing_values(X, y)
%HANDLE_MISSING_VALUES Remove samples with missing values
    % Find rows with any NaN values
    missing_mask = any(isnan(X), 2) | isnan(y);
    
    if sum(missing_mask) > 0
        fprintf('Warning: Removing %d samples with missing values\n', sum(missing_mask));
        X_clean = X(~missing_mask, :);
        y_clean = y(~missing_mask);
    else
        fprintf('No missing values found\n');
        X_clean = X;
        y_clean = y;
    end
end

function display_data_summary(X, y, medv_values)
%DISPLAY_DATA_SUMMARY Show dataset statistics and class distribution
    fprintf('\n=== DATASET SUMMARY ===\n');
    fprintf('Total samples: %d\n', size(X, 1));
    fprintf('Features: %d\n', size(X, 2));
    fprintf('MEDV range: $%.1f - $%.1fk\n', min(medv_values), max(medv_values));
    
    % Class distribution
    class_counts = histcounts(y, [0, 1, 2, 3]);
    fprintf('\nClass distribution:\n');
    fprintf('  Class 0 (Low): %d samples (%.1f%%)\n', class_counts(1), 100*class_counts(1)/length(y));
    fprintf('  Class 1 (Medium): %d samples (%.1f%%)\n', class_counts(2), 100*class_counts(2)/length(y));
    fprintf('  Class 2 (High): %d samples (%.1f%%)\n', class_counts(3), 100*class_counts(3)/length(y));
    
    % Feature statistics
    fprintf('\nFeature ranges:\n');
    feature_names = get_feature_names();
    for i = 1:min(6, size(X, 2))  % Show first 6 features
        fprintf('  %s: %.3f - %.3f\n', feature_names{i}, min(X(:,i)), max(X(:,i)));
    end
    if size(X, 2) > 6
        fprintf('  ... and %d more features\n', size(X, 2) - 6);
    end
end
