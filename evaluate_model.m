function [metrics, confusion_matrices] = evaluate_model(models, X_val, y_val, X_test, y_test, options)
%EVALUATE_MODEL Evaluate SVM models on validation and test sets
%
% Purpose: Calculate comprehensive performance metrics for trained SVM models
%
% Inputs:
%   models - struct containing trained SVM models (linear, rbf, polynomial)
%   X_val - double matrix [n_val x n_features], validation features
%   y_val - double vector [n_val x 1], validation labels
%   X_test - double matrix [n_test x n_features], test features  
%   y_test - double vector [n_test x 1], test labels
%   options - struct with evaluation options:
%       .compute_roc - logical, compute ROC curves (default: true)
%       .compute_pr - logical, compute PR curves (default: true)
%       .save_results - logical, save results to file (default: true)
%
% Outputs:
%   metrics - struct containing performance metrics:
%       .validation - validation set metrics for each model
%       .test - test set metrics for each model
%       Fields: accuracy, precision, recall, f1_score (macro, weighted)
%   confusion_matrices - struct with confusion matrices:
%       .validation - validation confusion matrices
%       .test - test confusion matrices
%
% Metrics Calculated:
%   - Accuracy, Precision, Recall, F1-score (per class and averaged)
%   - Macro average (unweighted mean)
%   - Weighted average (weighted by support)
%   - Confusion matrices (3x3 for each model)
%
% Author: Housing Classification Project
% Date: 2024

    if nargin < 6
        options = struct();
    end
    
    % Set default options
    options = set_default_options(options);
    
    % Initialize output structures
    metrics = struct();
    confusion_matrices = struct();
    
    model_names = {'linear', 'rbf', 'polynomial'};
    
    % Evaluate each model on validation set
    fprintf('Evaluating models on validation set...\n');
    metrics.validation = struct();
    confusion_matrices.validation = struct();
    
    for i = 1:length(model_names)
        model_name = model_names{i};
        model = models.(model_name);
        
        [val_metrics, val_cm] = evaluate_single_model(model, X_val, y_val, model_name);
        metrics.validation.(model_name) = val_metrics;
        confusion_matrices.validation.(model_name) = val_cm;
    end
    
    % Evaluate each model on test set
    fprintf('Evaluating models on test set...\n');
    metrics.test = struct();
    confusion_matrices.test = struct();
    
    for i = 1:length(model_names)
        model_name = model_names{i};
        model = models.(model_name);
        
        [test_metrics, test_cm] = evaluate_single_model(model, X_test, y_test, model_name);
        metrics.test.(model_name) = test_metrics;
        confusion_matrices.test.(model_name) = test_cm;
    end
    
    % Display comprehensive evaluation summary
    display_evaluation_summary(metrics);
    
    % Save results if requested
    if options.save_results
        save_evaluation_results(metrics, confusion_matrices);
    end
    
    fprintf('Model evaluation completed: validation and test sets\n');
end

function options = set_default_options(options)
%SET_DEFAULT_OPTIONS Set default evaluation options
    if ~isfield(options, 'compute_roc'), options.compute_roc = true; end
    if ~isfield(options, 'compute_pr'), options.compute_pr = true; end
    if ~isfield(options, 'save_results'), options.save_results = true; end
end

function [model_metrics, confusion_matrix] = evaluate_single_model(model, X, y, model_name)
%EVALUATE_SINGLE_MODEL Evaluate a single SVM model
    % Make predictions
    y_pred = predict(model, X);
    
    % Calculate confusion matrix
    confusion_matrix = calculate_confusion_matrix(y, y_pred);
    
    % Calculate metrics
    model_metrics = calculate_classification_metrics(y, y_pred, confusion_matrix);
    model_metrics.model_name = model_name;
    
    fprintf('  %s: Accuracy=%.1f%%, F1=%.3f\n', model_name, 100*model_metrics.accuracy, model_metrics.f1_macro);
end

function cm = calculate_confusion_matrix(y_true, y_pred)
%CALCULATE_CONFUSION_MATRIX Generate confusion matrix for 3-class problem
    % Initialize 3x3 confusion matrix
    cm = zeros(3, 3);
    
    % Fill confusion matrix
    for true_class = 0:2
        for pred_class = 0:2
            cm(true_class+1, pred_class+1) = sum(y_true == true_class & y_pred == pred_class);
        end
    end
end

function metrics = calculate_classification_metrics(y_true, y_pred, cm)
%CALCULATE_CLASSIFICATION_METRICS Calculate comprehensive classification metrics
    % Overall accuracy
    metrics.accuracy = sum(y_true == y_pred) / length(y_true);
    
    % Per-class metrics
    n_classes = size(cm, 1);
    precision = zeros(n_classes, 1);
    recall = zeros(n_classes, 1);
    f1_score = zeros(n_classes, 1);
    
    for i = 1:n_classes
        % True positives, false positives, false negatives
        TP = cm(i, i);
        FP = sum(cm(:, i)) - TP;
        FN = sum(cm(i, :)) - TP;
        
        % Calculate metrics (handle division by zero)
        if (TP + FP) > 0
            precision(i) = TP / (TP + FP);
        else
            precision(i) = 0;
        end
        
        if (TP + FN) > 0
            recall(i) = TP / (TP + FN);
        else
            recall(i) = 0;
        end
        
        if (precision(i) + recall(i)) > 0
            f1_score(i) = 2 * precision(i) * recall(i) / (precision(i) + recall(i));
        else
            f1_score(i) = 0;
        end
    end
    
    % Store per-class metrics
    metrics.precision_per_class = precision;
    metrics.recall_per_class = recall;
    metrics.f1_per_class = f1_score;
    
    % Calculate macro averages (unweighted)
    metrics.precision_macro = mean(precision);
    metrics.recall_macro = mean(recall);
    metrics.f1_macro = mean(f1_score);
    
    % Calculate weighted averages
    class_support = sum(cm, 2); % Number of samples per class
    total_samples = sum(class_support);
    
    if total_samples > 0
        weights = class_support / total_samples;
        metrics.precision_weighted = sum(precision .* weights);
        metrics.recall_weighted = sum(recall .* weights);
        metrics.f1_weighted = sum(f1_score .* weights);
    else
        metrics.precision_weighted = 0;
        metrics.recall_weighted = 0;
        metrics.f1_weighted = 0;
    end
    
    % Store class support
    metrics.support = class_support;
end

function display_evaluation_summary(metrics)
%DISPLAY_EVALUATION_SUMMARY Show comprehensive evaluation results
    fprintf('\n=== MODEL EVALUATION SUMMARY ===\n');
    
    datasets = {'validation', 'test'};
    model_names = {'linear', 'rbf', 'polynomial'};
    display_names = {'Linear', 'RBF', 'Polynomial'};
    
    for d = 1:length(datasets)
        dataset = datasets{d};
        fprintf('\n%s Set Results:\n', upper(dataset));
        fprintf('%-12s %8s %8s %8s %8s\n', 'Model', 'Accuracy', 'Prec.', 'Recall', 'F1');
        fprintf('%s\n', repmat('-', 1, 50));
        
        best_accuracy = 0;
        best_model = '';
        
        for m = 1:length(model_names)
            model_name = model_names{m};
            display_name = display_names{m};
            
            if isfield(metrics.(dataset), model_name)
                m_metrics = metrics.(dataset).(model_name);
                
                fprintf('%-12s %7.1f%% %7.3f %7.3f %7.3f\n', display_name, ...
                        100*m_metrics.accuracy, m_metrics.precision_macro, ...
                        m_metrics.recall_macro, m_metrics.f1_macro);
                
                if m_metrics.accuracy > best_accuracy
                    best_accuracy = m_metrics.accuracy;
                    best_model = display_name;
                end
            end
        end
        
        fprintf('\nBest %s performance: %s (%.1f%% accuracy)\n', dataset, best_model, 100*best_accuracy);
    end
    
    % Detailed per-class results for test set
    fprintf('\n=== PER-CLASS RESULTS (Test Set) ===\n');
    fprintf('%-12s %8s %8s %8s %8s\n', 'Class', 'Precision', 'Recall', 'F1-Score', 'Support');
    fprintf('%s\n', repmat('-', 1, 50));
    
    class_names = {'Low', 'Medium', 'High'};
    
    % Show results for best performing model on test set
    test_accuracies = [];
    for m = 1:length(model_names)
        if isfield(metrics.test, model_names{m})
            test_accuracies(m) = metrics.test.(model_names{m}).accuracy;
        else
            test_accuracies(m) = 0;
        end
    end
    
    [~, best_idx] = max(test_accuracies);
    best_model_name = model_names{best_idx};
    best_metrics = metrics.test.(best_model_name);
    
    fprintf('Results for best model (%s):\n', display_names{best_idx});
    for i = 1:3
        fprintf('%-12s %8.3f %8.3f %8.3f %8d\n', class_names{i}, ...
                best_metrics.precision_per_class(i), best_metrics.recall_per_class(i), ...
                best_metrics.f1_per_class(i), best_metrics.support(i));
    end
end

function save_evaluation_results(metrics, confusion_matrices)
%SAVE_EVALUATION_RESULTS Save evaluation results to file
    try
        if ~exist('results', 'dir')
            mkdir('results');
        end
        
        timestamp = datestr(now, 'yyyy-mm-dd_HH-MM-SS');
        filename = sprintf('results/evaluation_results_%s.mat', timestamp);
        
        save(filename, 'metrics', 'confusion_matrices');
        fprintf('Evaluation results saved to: %s\n', filename);
    catch ME
        fprintf('Warning: Could not save evaluation results: %s\n', ME.message);
    end
end
