function [models, training_results] = train_svm(X_train, y_train, options)
%TRAIN_SVM Train Linear, RBF, and Polynomial SVM models
%
% Purpose: Train three types of SVM classifiers with specified parameters
%
% Inputs:
%   X_train - double matrix [n_samples x n_features], training features
%   y_train - double vector [n_samples x 1], training labels
%   options - struct with training options:
%       .linear_C - regularization parameter for Linear SVM (default: 1)
%       .rbf_C - regularization parameter for RBF SVM (default: 1)
%       .rbf_gamma - RBF kernel parameter (default: 'auto')
%       .poly_C - regularization parameter for Polynomial SVM (default: 1)
%       .poly_degree - polynomial degree (default: 3)
%       .poly_coef0 - polynomial coefficient (default: 0)
%
% Outputs:
%   models - struct containing trained SVM models:
%       .linear - Linear SVM model
%       .rbf - RBF SVM model  
%       .polynomial - Polynomial SVM model
%   training_results - struct with training metrics:
%       .training_time - time taken for each model
%       .n_support_vectors - number of support vectors
%       .training_accuracy - accuracy on training set
%
% Author: Housing Classification Project
% Date: 2024

    if nargin < 3
        options = struct();
    end
    
    % Set default options
    options = set_default_options(options);
    
    % Initialize models and results structures
    models = struct();
    training_results = struct();
    
    % Train Linear SVM
    fprintf('Training Linear SVM...\n');
    tic;
    models.linear = train_linear_svm(X_train, y_train, options.linear_C);
    training_time = toc;
    training_results.linear = calculate_training_metrics(models.linear, X_train, y_train, 'Linear');
    training_results.linear.training_time = training_time;
    
    % Train RBF SVM
    fprintf('Training RBF SVM...\n');
    tic;
    models.rbf = train_rbf_svm(X_train, y_train, options.rbf_C, options.rbf_gamma);
    training_time = toc;
    training_results.rbf = calculate_training_metrics(models.rbf, X_train, y_train, 'RBF');
    training_results.rbf.training_time = training_time;
    
    % Train Polynomial SVM
    fprintf('Training Polynomial SVM...\n');
    tic;
    models.polynomial = train_poly_svm(X_train, y_train, options.poly_C, options.poly_degree, options.poly_coef0);
    training_time = toc;
    training_results.polynomial = calculate_training_metrics(models.polynomial, X_train, y_train, 'Polynomial');
    training_results.polynomial.training_time = training_time;
    
    % Display training summary
    display_training_summary(training_results);
    
    fprintf('SVM training completed: 3 models trained\n');
end

function options = set_default_options(options)
%SET_DEFAULT_OPTIONS Set default training options
    if ~isfield(options, 'linear_C'), options.linear_C = 1; end
    if ~isfield(options, 'rbf_C'), options.rbf_C = 1; end
    if ~isfield(options, 'rbf_gamma'), options.rbf_gamma = 'auto'; end
    if ~isfield(options, 'poly_C'), options.poly_C = 1; end
    if ~isfield(options, 'poly_degree'), options.poly_degree = 3; end
    if ~isfield(options, 'poly_coef0'), options.poly_coef0 = 0; end
end

function model = train_linear_svm(X_train, y_train, C)
%TRAIN_LINEAR_SVM Train Linear SVM classifier
    try
        % Use fitcecoc for multiclass SVM (MATLAB 2019a compatible)
        template = templateSVM('KernelFunction', 'linear', 'BoxConstraint', C, ...
                              'Standardize', false); % Already standardized
        model = fitcecoc(X_train, y_train, 'Learners', template);
        fprintf('  Linear SVM trained successfully (C=%.3f)\n', C);
    catch ME
        error('Linear SVM training failed: %s', ME.message);
    end
end

function model = train_rbf_svm(X_train, y_train, C, gamma)
%TRAIN_RBF_SVM Train RBF (Gaussian) SVM classifier
    try
        % Handle 'auto' gamma
        if ischar(gamma) && strcmp(gamma, 'auto')
            gamma = 1 / size(X_train, 2); % sklearn default: 1/n_features
        end
        
        template = templateSVM('KernelFunction', 'gaussian', 'BoxConstraint', C, ...
                              'KernelScale', sqrt(1/(2*gamma)), 'Standardize', false);
        model = fitcecoc(X_train, y_train, 'Learners', template);
        fprintf('  RBF SVM trained successfully (C=%.3f, gamma=%.6f)\n', C, gamma);
    catch ME
        error('RBF SVM training failed: %s', ME.message);
    end
end

function model = train_poly_svm(X_train, y_train, C, degree, coef0)
%TRAIN_POLY_SVM Train Polynomial SVM classifier
    try
        template = templateSVM('KernelFunction', 'polynomial', 'BoxConstraint', C, ...
                              'PolynomialOrder', degree, 'KernelOffset', coef0, ...
                              'Standardize', false);
        model = fitcecoc(X_train, y_train, 'Learners', template);
        fprintf('  Polynomial SVM trained successfully (C=%.3f, degree=%d, coef0=%.1f)\n', ...
                C, degree, coef0);
    catch ME
        error('Polynomial SVM training failed: %s', ME.message);
    end
end

function results = calculate_training_metrics(model, X_train, y_train, model_name)
%CALCULATE_TRAINING_METRICS Calculate training performance metrics
    % Make predictions
    y_pred = predict(model, X_train);
    
    % Calculate accuracy
    accuracy = sum(y_pred == y_train) / length(y_train);
    
    % Count support vectors (approximate for multiclass)
    n_support_vectors = 0;
    try
        % Access binary learners in ECOC model
        for i = 1:length(model.BinaryLearners)
            if ~isempty(model.BinaryLearners{i}) && isprop(model.BinaryLearners{i}, 'SupportVectorIndices')
                n_support_vectors = n_support_vectors + length(model.BinaryLearners{i}.SupportVectorIndices);
            end
        end
    catch
        n_support_vectors = NaN; % Fallback if access fails
    end
    
    % Store results
    results.accuracy = accuracy;
    results.n_support_vectors = n_support_vectors;
    results.n_training_samples = length(y_train);
    results.model_name = model_name;
    
    fprintf('  %s training accuracy: %.1f%%\n', model_name, 100*accuracy);
end

function display_training_summary(training_results)
%DISPLAY_TRAINING_SUMMARY Show comprehensive training summary
    fprintf('\n=== SVM TRAINING SUMMARY ===\n');
    
    model_names = {'linear', 'rbf', 'polynomial'};
    display_names = {'Linear', 'RBF', 'Polynomial'};
    
    for i = 1:length(model_names)
        model_type = model_names{i};
        display_name = display_names{i};
        results = training_results.(model_type);
        
        fprintf('%s SVM:\n', display_name);
        fprintf('  Training Time: %.3f seconds\n', results.training_time);
        fprintf('  Training Accuracy: %.1f%%\n', 100*results.accuracy);
        if ~isnan(results.n_support_vectors)
            sv_ratio = results.n_support_vectors / results.n_training_samples;
            fprintf('  Support Vectors: %d (%.1f%% of training data)\n', ...
                    results.n_support_vectors, 100*sv_ratio);
        end
        fprintf('\n');
    end
    
    % Find best training model
    accuracies = [training_results.linear.accuracy, training_results.rbf.accuracy, ...
                  training_results.polynomial.accuracy];
    [best_acc, best_idx] = max(accuracies);
    fprintf('Best training performance: %s SVM (%.1f%% accuracy)\n', ...
            display_names{best_idx}, 100*best_acc);
end
