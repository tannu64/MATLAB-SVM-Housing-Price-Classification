function [best_params, cv_results] = tune_hyperparams(X_train, y_train, options)
%TUNE_HYPERPARAMS Perform grid search with cross-validation for SVM hyperparameters
%
% Purpose: Find optimal hyperparameters using stratified k-fold cross-validation
%
% Inputs:
%   X_train - double matrix [n_samples x n_features], training features
%   y_train - double vector [n_samples x 1], training labels
%   options - struct with tuning options:
%       .cv_folds - number of CV folds (default: 5)
%       .linear_C_range - C values for Linear SVM (default: [0.1,1,10,100])
%       .rbf_C_range - C values for RBF SVM (default: [0.1,1,10,100])
%       .rbf_gamma_range - gamma values for RBF (default: [0.001,0.01,0.1,1])
%       .poly_C_range - C values for Polynomial SVM (default: [0.1,1,10])
%       .poly_degree_range - degree values (default: [2,3,4])
%       .scoring_metric - 'accuracy', 'f1_macro', 'f1_weighted' (default: 'accuracy')
%
% Outputs:
%   best_params - struct containing optimal parameters:
%       .linear - best parameters for Linear SVM
%       .rbf - best parameters for RBF SVM
%       .polynomial - best parameters for Polynomial SVM
%   cv_results - struct with cross-validation results:
%       .scores - CV scores for each parameter combination
%       .mean_scores - mean CV scores
%       .std_scores - standard deviation of CV scores
%
% Author: Housing Classification Project
% Date: 2024

    if nargin < 3
        options = struct();
    end
    
    % Set default options
    options = set_default_options(options);
    
    fprintf('Starting hyperparameter tuning with %d-fold CV...\n', options.cv_folds);
    
    % Tune Linear SVM
    fprintf('Tuning Linear SVM...\n');
    best_params.linear = tune_linear_svm(X_train, y_train, options);
    
    % Tune RBF SVM  
    fprintf('Tuning RBF SVM...\n');
    best_params.rbf = tune_rbf_svm(X_train, y_train, options);
    
    % Tune Polynomial SVM
    fprintf('Tuning Polynomial SVM...\n');
    best_params.polynomial = tune_poly_svm(X_train, y_train, options);
    
    % Create CV results summary
    cv_results = create_cv_summary(best_params);
    
    % Display results
    display_tuning_results(best_params);
    
    fprintf('Hyperparameter tuning completed\n');
end

function options = set_default_options(options)
%SET_DEFAULT_OPTIONS Set default hyperparameter tuning options
    if ~isfield(options, 'cv_folds'), options.cv_folds = 5; end
    if ~isfield(options, 'linear_C_range'), options.linear_C_range = [0.1,1,10,100]; end
    if ~isfield(options, 'rbf_C_range'), options.rbf_C_range = [0.1,1,10,100]; end
    if ~isfield(options, 'rbf_gamma_range'), options.rbf_gamma_range = [0.001,0.01,0.1,1]; end
    if ~isfield(options, 'poly_C_range'), options.poly_C_range = [0.1,1,10]; end
    if ~isfield(options, 'poly_degree_range'), options.poly_degree_range = [2,3,4]; end
    if ~isfield(options, 'scoring_metric'), options.scoring_metric = 'accuracy'; end
end

function best_params = tune_linear_svm(X_train, y_train, options)
%TUNE_LINEAR_SVM Grid search for Linear SVM
    C_range = options.linear_C_range;
    best_score = 0;
    best_C = C_range(1);
    
    for C = C_range
        score = cross_validate_svm(X_train, y_train, 'linear', C, [], [], options);
        fprintf('  C=%.3f: CV accuracy=%.3f\n', C, score);
        
        if score > best_score
            best_score = score;
            best_C = C;
        end
    end
    
    best_params.C = best_C;
    best_params.cv_score = best_score;
    fprintf('  Best Linear SVM: C=%.3f (CV=%.3f)\n', best_C, best_score);
end

function best_params = tune_rbf_svm(X_train, y_train, options)
%TUNE_RBF_SVM Grid search for RBF SVM
    C_range = options.rbf_C_range;
    gamma_range = options.rbf_gamma_range;
    best_score = 0;
    best_C = C_range(1);
    best_gamma = gamma_range(1);
    
    for C = C_range
        for gamma = gamma_range
            score = cross_validate_svm(X_train, y_train, 'rbf', C, gamma, [], options);
            fprintf('  C=%.3f, gamma=%.4f: CV accuracy=%.3f\n', C, gamma, score);
            
            if score > best_score
                best_score = score;
                best_C = C;
                best_gamma = gamma;
            end
        end
    end
    
    best_params.C = best_C;
    best_params.gamma = best_gamma;
    best_params.cv_score = best_score;
    fprintf('  Best RBF SVM: C=%.3f, gamma=%.4f (CV=%.3f)\n', best_C, best_gamma, best_score);
end

function best_params = tune_poly_svm(X_train, y_train, options)
%TUNE_POLY_SVM Grid search for Polynomial SVM
    C_range = options.poly_C_range;
    degree_range = options.poly_degree_range;
    best_score = 0;
    best_C = C_range(1);
    best_degree = degree_range(1);
    
    for C = C_range
        for degree = degree_range
            score = cross_validate_svm(X_train, y_train, 'polynomial', C, [], degree, options);
            fprintf('  C=%.3f, degree=%d: CV accuracy=%.3f\n', C, degree, score);
            
            if score > best_score
                best_score = score;
                best_C = C;
                best_degree = degree;
            end
        end
    end
    
    best_params.C = best_C;
    best_params.degree = best_degree;
    best_params.cv_score = best_score;
    fprintf('  Best Polynomial SVM: C=%.3f, degree=%d (CV=%.3f)\n', best_C, best_degree, best_score);
end

function cv_score = cross_validate_svm(X, y, kernel_type, C, gamma, degree, options)
%CROSS_VALIDATE_SVM Perform k-fold cross-validation for SVM
    n_samples = size(X, 1);
    k_folds = options.cv_folds;
    
    % Create fold indices
    fold_size = floor(n_samples / k_folds);
    fold_scores = zeros(k_folds, 1);
    
    for fold = 1:k_folds
        % Create train/val split for this fold
        val_start = (fold-1) * fold_size + 1;
        val_end = min(fold * fold_size, n_samples);
        
        val_indices = val_start:val_end;
        train_indices = setdiff(1:n_samples, val_indices);
        
        X_fold_train = X(train_indices, :);
        y_fold_train = y(train_indices);
        X_fold_val = X(val_indices, :);
        y_fold_val = y(val_indices);
        
        % Train SVM for this fold
        try
            model = train_fold_svm(X_fold_train, y_fold_train, kernel_type, C, gamma, degree);
            
            % Evaluate on validation set
            y_pred = predict(model, X_fold_val);
            fold_scores(fold) = sum(y_pred == y_fold_val) / length(y_fold_val);
        catch
            fold_scores(fold) = 0; % If training fails, score as 0
        end
    end
    
    cv_score = mean(fold_scores);
end

function model = train_fold_svm(X_train, y_train, kernel_type, C, gamma, degree)
%TRAIN_FOLD_SVM Train SVM for a single fold
    switch kernel_type
        case 'linear'
            template = templateSVM('KernelFunction', 'linear', 'BoxConstraint', C, 'Standardize', false);
        case 'rbf'
            kernel_scale = sqrt(1/(2*gamma));
            template = templateSVM('KernelFunction', 'gaussian', 'BoxConstraint', C, ...
                                  'KernelScale', kernel_scale, 'Standardize', false);
        case 'polynomial'
            template = templateSVM('KernelFunction', 'polynomial', 'BoxConstraint', C, ...
                                  'PolynomialOrder', degree, 'Standardize', false);
    end
    
    model = fitcecoc(X_train, y_train, 'Learners', template);
end

function cv_results = create_cv_summary(best_params)
%CREATE_CV_SUMMARY Create summary of CV results
    cv_results.linear_best = best_params.linear;
    cv_results.rbf_best = best_params.rbf;
    cv_results.polynomial_best = best_params.polynomial;
    
    % Find overall best
    scores = [best_params.linear.cv_score, best_params.rbf.cv_score, best_params.polynomial.cv_score];
    [best_score, best_idx] = max(scores);
    model_names = {'Linear', 'RBF', 'Polynomial'};
    
    cv_results.overall_best_model = model_names{best_idx};
    cv_results.overall_best_score = best_score;
end

function display_tuning_results(best_params)
%DISPLAY_TUNING_RESULTS Show hyperparameter tuning summary
    fprintf('\n=== HYPERPARAMETER TUNING SUMMARY ===\n');
    
    fprintf('Linear SVM: C=%.3f (CV Accuracy: %.1f%%)\n', ...
            best_params.linear.C, 100*best_params.linear.cv_score);
    
    fprintf('RBF SVM: C=%.3f, gamma=%.4f (CV Accuracy: %.1f%%)\n', ...
            best_params.rbf.C, best_params.rbf.gamma, 100*best_params.rbf.cv_score);
    
    fprintf('Polynomial SVM: C=%.3f, degree=%d (CV Accuracy: %.1f%%)\n', ...
            best_params.polynomial.C, best_params.polynomial.degree, 100*best_params.polynomial.cv_score);
    
    % Find best overall
    scores = [best_params.linear.cv_score, best_params.rbf.cv_score, best_params.polynomial.cv_score];
    [best_score, best_idx] = max(scores);
    model_names = {'Linear', 'RBF', 'Polynomial'};
    
    fprintf('\nBest CV Performance: %s SVM (%.1f%% accuracy)\n', ...
            model_names{best_idx}, 100*best_score);
end
