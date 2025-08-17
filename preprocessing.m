function [X_clean, y_clean, preprocess_params] = preprocessing(X, y, options)
%PREPROCESSING Handle missing values, outliers, and feature scaling
%
% Purpose: Clean and scale features for SVM training
%
% Inputs:
%   X - double matrix [n_samples x n_features], raw feature matrix
%   y - double vector [n_samples x 1], class labels
%   options - struct with preprocessing options:
%       .missing_method - 'median', 'mean', 'mode' (default: 'median')
%       .outlier_method - 'iqr', 'zscore', 'percentile' (default: 'iqr')
%       .scaling_method - 'zscore', 'minmax', 'robust' (default: 'zscore')
%       .outlier_threshold - threshold for outlier detection (default: 1.5)
%
% Outputs:
%   X_clean - double matrix, preprocessed features
%   y_clean - double vector, corresponding labels (after outlier removal)
%   preprocess_params - struct containing:
%       .mu, .sigma - scaling parameters
%       .outlier_indices - removed sample indices
%       .missing_stats - imputation statistics
%
% Author: Housing Classification Project
% Date: 2024

    if nargin < 3
        options = struct();
    end
    
    % Set default options
    options = set_default_options(options);
    
    % Handle missing values
    [X_imputed, missing_stats] = handle_missing_values(X, options.missing_method);
    
    % Detect and remove outliers
    [X_no_outliers, y_no_outliers, outlier_indices] = remove_outliers(X_imputed, y, options);
    
    % Apply feature scaling
    [X_clean, scaling_params] = apply_scaling(X_no_outliers, options.scaling_method);
    y_clean = y_no_outliers;
    
    % Save preprocessing parameters
    preprocess_params = struct();
    preprocess_params.missing_stats = missing_stats;
    preprocess_params.outlier_indices = outlier_indices;
    preprocess_params.scaling_params = scaling_params;
    preprocess_params.options = options;
    
    % Display preprocessing summary
    display_preprocessing_summary(X, X_clean, y, y_clean, preprocess_params);
    
    fprintf('Preprocessing completed: %d → %d samples\n', size(X,1), size(X_clean,1));
end

function options = set_default_options(options)
%SET_DEFAULT_OPTIONS Set default preprocessing options
    if ~isfield(options, 'missing_method'), options.missing_method = 'median'; end
    if ~isfield(options, 'outlier_method'), options.outlier_method = 'iqr'; end
    if ~isfield(options, 'scaling_method'), options.scaling_method = 'zscore'; end
    if ~isfield(options, 'outlier_threshold'), options.outlier_threshold = 1.5; end
end

function [X_imputed, missing_stats] = handle_missing_values(X, method)
%HANDLE_MISSING_VALUES Impute missing values using specified method
    missing_stats = struct();
    missing_stats.total_missing = sum(isnan(X(:)));
    missing_stats.missing_per_feature = sum(isnan(X), 1);
    
    if missing_stats.total_missing == 0
        fprintf('No missing values found\n');
        X_imputed = X;
        return;
    end
    
    fprintf('Found %d missing values, using %s imputation\n', missing_stats.total_missing, method);
    X_imputed = X;
    
    for i = 1:size(X, 2)
        missing_mask = isnan(X(:, i));
        if sum(missing_mask) > 0
            switch method
                case 'median'
                    fill_value = median(X(~missing_mask, i));
                case 'mean'
                    fill_value = mean(X(~missing_mask, i));
                case 'mode'
                    fill_value = mode(X(~missing_mask, i));
                otherwise
                    error('Unknown imputation method: %s', method);
            end
            X_imputed(missing_mask, i) = fill_value;
            missing_stats.impute_values(i) = fill_value;
        end
    end
end

function [X_clean, y_clean, outlier_indices] = remove_outliers(X, y, options)
%REMOVE_OUTLIERS Detect and remove outliers using specified method
    n_samples = size(X, 1);
    
    switch options.outlier_method
        case 'iqr'
            outlier_mask = detect_outliers_iqr(X, options.outlier_threshold);
        case 'zscore'
            outlier_mask = detect_outliers_zscore(X, options.outlier_threshold);
        case 'percentile'
            outlier_mask = detect_outliers_percentile(X, options.outlier_threshold);
        otherwise
            error('Unknown outlier detection method: %s', options.outlier_method);
    end
    
    outlier_indices = find(outlier_mask);
    n_outliers = sum(outlier_mask);
    
    if n_outliers > 0
        fprintf('Removing %d outliers (%.1f%%) using %s method\n', ...
                n_outliers, 100*n_outliers/n_samples, options.outlier_method);
        X_clean = X(~outlier_mask, :);
        y_clean = y(~outlier_mask);
    else
        fprintf('No outliers detected\n');
        X_clean = X;
        y_clean = y;
    end
end

function outlier_mask = detect_outliers_iqr(X, threshold)
%DETECT_OUTLIERS_IQR Use IQR method for outlier detection
    outlier_mask = false(size(X, 1), 1);
    for i = 1:size(X, 2)
        Q1 = prctile(X(:, i), 25);
        Q3 = prctile(X(:, i), 75);
        IQR = Q3 - Q1;
        lower_bound = Q1 - threshold * IQR;
        upper_bound = Q3 + threshold * IQR;
        feature_outliers = X(:, i) < lower_bound | X(:, i) > upper_bound;
        outlier_mask = outlier_mask | feature_outliers;
    end
end

function outlier_mask = detect_outliers_zscore(X, threshold)
%DETECT_OUTLIERS_ZSCORE Use Z-score method for outlier detection
    z_scores = abs(zscore(X));
    outlier_mask = any(z_scores > threshold, 2);
end

function outlier_mask = detect_outliers_percentile(X, threshold)
%DETECT_OUTLIERS_PERCENTILE Use percentile method for outlier detection
    lower_perc = threshold;
    upper_perc = 100 - threshold;
    outlier_mask = false(size(X, 1), 1);
    for i = 1:size(X, 2)
        lower_bound = prctile(X(:, i), lower_perc);
        upper_bound = prctile(X(:, i), upper_perc);
        feature_outliers = X(:, i) < lower_bound | X(:, i) > upper_bound;
        outlier_mask = outlier_mask | feature_outliers;
    end
end

function [X_scaled, scaling_params] = apply_scaling(X, method)
%APPLY_SCALING Scale features using specified method
    scaling_params = struct();
    scaling_params.method = method;
    
    switch method
        case 'zscore'
            [X_scaled, scaling_params.mu, scaling_params.sigma] = zscore(X);
            scaling_params.mu(isnan(scaling_params.mu)) = 0;
            scaling_params.sigma(isnan(scaling_params.sigma)) = 1;
            
        case 'minmax'
            scaling_params.min_vals = min(X);
            scaling_params.max_vals = max(X);
            scaling_params.range = scaling_params.max_vals - scaling_params.min_vals;
            scaling_params.range(scaling_params.range == 0) = 1; % Avoid division by zero
            X_scaled = (X - scaling_params.min_vals) ./ scaling_params.range;
            
        case 'robust'
            scaling_params.median_vals = median(X);
            scaling_params.iqr_vals = iqr(X);
            scaling_params.iqr_vals(scaling_params.iqr_vals == 0) = 1; % Avoid division by zero
            X_scaled = (X - scaling_params.median_vals) ./ scaling_params.iqr_vals;
            
        otherwise
            error('Unknown scaling method: %s', method);
    end
    
    fprintf('Applied %s scaling\n', method);
end

function display_preprocessing_summary(X_orig, X_clean, y_orig, y_clean, params)
%DISPLAY_PREPROCESSING_SUMMARY Show preprocessing statistics
    fprintf('\n=== PREPROCESSING SUMMARY ===\n');
    fprintf('Original samples: %d\n', size(X_orig, 1));
    fprintf('Final samples: %d (%.1f%% retained)\n', size(X_clean, 1), ...
            100*size(X_clean, 1)/size(X_orig, 1));
    
    if params.missing_stats.total_missing > 0
        fprintf('Missing values imputed: %d\n', params.missing_stats.total_missing);
    end
    
    if ~isempty(params.outlier_indices)
        fprintf('Outliers removed: %d\n', length(params.outlier_indices));
    end
    
    fprintf('Scaling method: %s\n', params.scaling_params.method);
    
    % Class distribution after preprocessing
    class_counts = histcounts(y_clean, [0, 1, 2, 3]);
    fprintf('\nFinal class distribution:\n');
    fprintf('  Low: %d (%.1f%%)\n', class_counts(1), 100*class_counts(1)/length(y_clean));
    fprintf('  Medium: %d (%.1f%%)\n', class_counts(2), 100*class_counts(2)/length(y_clean));
    fprintf('  High: %d (%.1f%%)\n', class_counts(3), 100*class_counts(3)/length(y_clean));
end
