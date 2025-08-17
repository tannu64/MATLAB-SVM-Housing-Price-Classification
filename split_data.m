function [X_train, X_val, X_test, y_train, y_val, y_test] = split_data(X, y, options)
%SPLIT_DATA Perform stratified train/validation/test split
%
% Purpose: Split data while maintaining class distribution proportions
%
% Inputs:
%   X - double matrix [n_samples x n_features], feature matrix
%   y - double vector [n_samples x 1], class labels
%   options - struct with split options:
%       .train_ratio - training set proportion (default: 0.7)
%       .val_ratio - validation set proportion (default: 0.15)
%       .test_ratio - test set proportion (default: 0.15)
%       .random_seed - random seed for reproducibility (default: 42)
%       .stratify - logical, maintain class distribution (default: true)
%
% Outputs:
%   X_train, X_val, X_test - feature matrices for each split
%   y_train, y_val, y_test - label vectors for each split
%
% Notes:
%   - Ensures each class is represented proportionally in all splits
%   - Uses stratified sampling to handle class imbalance
%   - Sets random seed for reproducible results
%
% Author: Housing Classification Project
% Date: 2024

    if nargin < 3
        options = struct();
    end
    
    % Set default options
    options = set_default_options(options);
    
    % Set random seed for reproducibility
    rng(options.random_seed);
    
    % Validate split ratios
    total_ratio = options.train_ratio + options.val_ratio + options.test_ratio;
    if abs(total_ratio - 1.0) > 1e-6
        error('Split ratios must sum to 1.0, got %.3f', total_ratio);
    end
    
    % Perform stratified split
    if options.stratify
        [X_train, X_val, X_test, y_train, y_val, y_test] = stratified_split(X, y, options);
    else
        [X_train, X_val, X_test, y_train, y_val, y_test] = random_split(X, y, options);
    end
    
    % Display split summary
    display_split_summary(y_train, y_val, y_test, options);
    
    fprintf('Data splitting completed: Train=%d, Val=%d, Test=%d\n', ...
            length(y_train), length(y_val), length(y_test));
end

function options = set_default_options(options)
%SET_DEFAULT_OPTIONS Set default splitting options
    if ~isfield(options, 'train_ratio'), options.train_ratio = 0.7; end
    if ~isfield(options, 'val_ratio'), options.val_ratio = 0.15; end
    if ~isfield(options, 'test_ratio'), options.test_ratio = 0.15; end
    if ~isfield(options, 'random_seed'), options.random_seed = 42; end
    if ~isfield(options, 'stratify'), options.stratify = true; end
end

function [X_train, X_val, X_test, y_train, y_val, y_test] = stratified_split(X, y, options)
%STRATIFIED_SPLIT Perform stratified split maintaining class proportions
    unique_classes = unique(y);
    n_classes = length(unique_classes);
    
    % Initialize output arrays
    train_indices = [];
    val_indices = [];
    test_indices = [];
    
    % Split each class separately
    for i = 1:n_classes
        class_indices = find(y == unique_classes(i));
        n_class_samples = length(class_indices);
        
        % Calculate split sizes for this class
        n_train = round(n_class_samples * options.train_ratio);
        n_val = round(n_class_samples * options.val_ratio);
        n_test = n_class_samples - n_train - n_val;
        
        % Randomly shuffle indices for this class
        shuffled_indices = class_indices(randperm(n_class_samples));
        
        % Split indices
        class_train = shuffled_indices(1:n_train);
        class_val = shuffled_indices(n_train+1:n_train+n_val);
        class_test = shuffled_indices(n_train+n_val+1:end);
        
        % Accumulate indices
        train_indices = [train_indices; class_train];
        val_indices = [val_indices; class_val];
        test_indices = [test_indices; class_test];
    end
    
    % Create final splits
    X_train = X(train_indices, :);
    X_val = X(val_indices, :);
    X_test = X(test_indices, :);
    y_train = y(train_indices);
    y_val = y(val_indices);
    y_test = y(test_indices);
    
    fprintf('Stratified split: maintaining class proportions\n');
end

function [X_train, X_val, X_test, y_train, y_val, y_test] = random_split(X, y, options)
%RANDOM_SPLIT Perform random split without stratification
    n_samples = size(X, 1);
    
    % Calculate split sizes
    n_train = round(n_samples * options.train_ratio);
    n_val = round(n_samples * options.val_ratio);
    n_test = n_samples - n_train - n_val;
    
    % Create random indices
    shuffled_indices = randperm(n_samples);
    
    % Split indices
    train_indices = shuffled_indices(1:n_train);
    val_indices = shuffled_indices(n_train+1:n_train+n_val);
    test_indices = shuffled_indices(n_train+n_val+1:end);
    
    % Create final splits
    X_train = X(train_indices, :);
    X_val = X(val_indices, :);
    X_test = X(test_indices, :);
    y_train = y(train_indices);
    y_val = y(val_indices);
    y_test = y(test_indices);
    
    fprintf('Random split: no stratification\n');
end

function display_split_summary(y_train, y_val, y_test, options)
%DISPLAY_SPLIT_SUMMARY Show split statistics and class distributions
    fprintf('\n=== DATA SPLIT SUMMARY ===\n');
    fprintf('Split ratios: Train=%.1f%%, Val=%.1f%%, Test=%.1f%%\n', ...
            100*options.train_ratio, 100*options.val_ratio, 100*options.test_ratio);
    fprintf('Actual sizes: Train=%d, Val=%d, Test=%d\n', ...
            length(y_train), length(y_val), length(y_test));
    
    % Class distribution in each split
    fprintf('\nClass distribution:\n');
    
    % Training set
    train_counts = histcounts(y_train, [0, 1, 2, 3]);
    fprintf('Training:   Low=%d (%.1f%%), Med=%d (%.1f%%), High=%d (%.1f%%)\n', ...
            train_counts(1), 100*train_counts(1)/length(y_train), ...
            train_counts(2), 100*train_counts(2)/length(y_train), ...
            train_counts(3), 100*train_counts(3)/length(y_train));
    
    % Validation set
    val_counts = histcounts(y_val, [0, 1, 2, 3]);
    fprintf('Validation: Low=%d (%.1f%%), Med=%d (%.1f%%), High=%d (%.1f%%)\n', ...
            val_counts(1), 100*val_counts(1)/length(y_val), ...
            val_counts(2), 100*val_counts(2)/length(y_val), ...
            val_counts(3), 100*val_counts(3)/length(y_val));
    
    % Test set
    test_counts = histcounts(y_test, [0, 1, 2, 3]);
    fprintf('Test:       Low=%d (%.1f%%), Med=%d (%.1f%%), High=%d (%.1f%%)\n', ...
            test_counts(1), 100*test_counts(1)/length(y_test), ...
            test_counts(2), 100*test_counts(2)/length(y_test), ...
            test_counts(3), 100*test_counts(3)/length(y_test));
end
