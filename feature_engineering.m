function [X_engineered, feature_names_new, engineering_params] = feature_engineering(X, feature_names, options)
%FEATURE_ENGINEERING Create new features and perform feature selection
%
% Purpose: Engineer features and select most informative ones for SVM
%
% Inputs:
%   X - double matrix [n_samples x n_features], preprocessed features
%   feature_names - cell array, original feature names
%   options - struct with engineering options:
%       .create_features - logical, create engineered features (default: true)
%       .select_features - logical, perform feature selection (default: true)
%       .selection_method - 'correlation', 'anova', 'rfe', 'pca' (default: 'correlation')
%       .max_features - max number of features to keep (default: 10)
%       .corr_threshold - correlation threshold for removal (default: 0.9)
%
% Outputs:
%   X_engineered - double matrix, features with engineering and selection
%   feature_names_new - cell array, updated feature names
%   engineering_params - struct containing:
%       .selected_indices - indices of selected features
%       .correlation_matrix - feature correlation matrix
%       .feature_importance - importance scores (if applicable)
%
% Author: Housing Classification Project
% Date: 2024

    if nargin < 3
        options = struct();
    end
    
    % Set default options
    options = set_default_options(options);
    
    % Create engineered features
    if options.create_features
        [X_with_features, feature_names_expanded] = create_engineered_features(X, feature_names);
        fprintf('Created %d engineered features\n', length(feature_names_expanded) - length(feature_names));
    else
        X_with_features = X;
        feature_names_expanded = feature_names;
    end
    
    % Perform feature selection
    if options.select_features
        [X_selected, feature_names_selected, selection_params] = perform_feature_selection(...
            X_with_features, feature_names_expanded, options);
        fprintf('Selected %d features from %d candidates\n', length(feature_names_selected), length(feature_names_expanded));
    else
        X_selected = X_with_features;
        feature_names_selected = feature_names_expanded;
        selection_params = struct();
    end
    
    % Prepare outputs
    X_engineered = X_selected;
    feature_names_new = feature_names_selected;
    
    % Save engineering parameters
    engineering_params = struct();
    engineering_params.original_features = feature_names;
    engineering_params.created_features = options.create_features;
    engineering_params.selected_features = options.select_features;
    engineering_params.selection_params = selection_params;
    engineering_params.options = options;
    
    % Display summary
    display_engineering_summary(feature_names, feature_names_new, engineering_params);
    
    fprintf('Feature engineering completed: %d → %d features\n', length(feature_names), length(feature_names_new));
end

function options = set_default_options(options)
%SET_DEFAULT_OPTIONS Set default feature engineering options
    if ~isfield(options, 'create_features'), options.create_features = true; end
    if ~isfield(options, 'select_features'), options.select_features = true; end
    if ~isfield(options, 'selection_method'), options.selection_method = 'correlation'; end
    if ~isfield(options, 'max_features'), options.max_features = 10; end
    if ~isfield(options, 'corr_threshold'), options.corr_threshold = 0.9; end
end

function [X_expanded, feature_names_expanded] = create_engineered_features(X, feature_names)
%CREATE_ENGINEERED_FEATURES Generate new features from existing ones
    % Original features: CRIM, ZN, INDUS, CHAS, NOX, RM, AGE, DIS, RAD, TAX, PTRATIO, B, LSTAT
    % Indices:           1     2   3      4     5    6   7    8    9    10   11       12 13
    
    % Create new features based on domain knowledge
    engineered_features = [];
    engineered_names = {};
    
    % Housing quality features
    if length(X(1,:)) >= 6 && length(X(1,:)) >= 7  % RM and AGE
        rooms_per_age = X(:,6) ./ (X(:,7) + 1);  % More rooms in newer buildings
        engineered_features = [engineered_features, rooms_per_age];
        engineered_names{end+1} = 'ROOMS_PER_AGE';
    end
    
    % Economic features
    if length(X(1,:)) >= 1 && length(X(1,:)) >= 10  % CRIM and TAX
        crime_tax_ratio = X(:,1) ./ (X(:,10) + 1);  % Crime relative to tax burden
        engineered_features = [engineered_features, crime_tax_ratio];
        engineered_names{end+1} = 'CRIME_TAX_RATIO';
    end
    
    % Accessibility features
    if length(X(1,:)) >= 9 && length(X(1,:)) >= 8  % RAD and DIS
        accessibility_score = X(:,9) ./ (X(:,8) + 0.1);  % Highway access vs employment distance
        engineered_features = [engineered_features, accessibility_score];
        engineered_names{end+1} = 'ACCESSIBILITY_SCORE';
    end
    
    % Socioeconomic features
    if length(X(1,:)) >= 13 && length(X(1,:)) >= 11  % LSTAT and PTRATIO
        socioeconomic_burden = X(:,13) + X(:,11);  % Combined disadvantage index
        engineered_features = [engineered_features, socioeconomic_burden];
        engineered_names{end+1} = 'SOCIOECONOMIC_BURDEN';
    end
    
    % Density features
    if length(X(1,:)) >= 6 && length(X(1,:)) >= 12  % RM and B
        room_diversity = X(:,6) .* (X(:,12) / 1000);  % Rooms weighted by community composition
        engineered_features = [engineered_features, room_diversity];
        engineered_names{end+1} = 'ROOM_DIVERSITY';
    end
    
    % Pollution vs quality
    if length(X(1,:)) >= 5 && length(X(1,:)) >= 6  % NOX and RM
        pollution_room_ratio = X(:,5) ./ (X(:,6) + 0.1);  % Pollution per room
        engineered_features = [engineered_features, pollution_room_ratio];
        engineered_names{end+1} = 'POLLUTION_ROOM_RATIO';
    end
    
    % Handle NaN/Inf values
    engineered_features(~isfinite(engineered_features)) = 0;
    
    % Combine original and engineered features
    X_expanded = [X, engineered_features];
    feature_names_expanded = [feature_names, engineered_names];
    
    fprintf('Created engineered features: %s\n', strjoin(engineered_names, ', '));
end

function [X_selected, feature_names_selected, selection_params] = perform_feature_selection(X, feature_names, options)
%PERFORM_FEATURE_SELECTION Select most informative features
    switch options.selection_method
        case 'correlation'
            [X_selected, feature_names_selected, selection_params] = correlation_based_selection(X, feature_names, options);
        case 'anova'
            [X_selected, feature_names_selected, selection_params] = anova_based_selection(X, feature_names, options);
        otherwise
            fprintf('Unknown selection method: %s, using correlation\n', options.selection_method);
            [X_selected, feature_names_selected, selection_params] = correlation_based_selection(X, feature_names, options);
    end
end

function [X_selected, feature_names_selected, selection_params] = correlation_based_selection(X, feature_names, options)
%CORRELATION_BASED_SELECTION Remove highly correlated features
    % Calculate correlation matrix
    corr_matrix = corr(X);
    
    % Find highly correlated pairs
    [high_corr_i, high_corr_j] = find(abs(corr_matrix) > options.corr_threshold & ...
                                      triu(ones(size(corr_matrix)), 1));
    
    % Determine features to remove (keep the first in each pair)
    features_to_remove = unique(high_corr_j);
    
    fprintf('Removing %d highly correlated features (threshold=%.2f)\n', ...
            length(features_to_remove), options.corr_threshold);
    
    % Select remaining features
    remaining_features = setdiff(1:size(X,2), features_to_remove);
    
    % Limit to max_features if specified
    if length(remaining_features) > options.max_features
        % Keep the first max_features (could be improved with variance ranking)
        remaining_features = remaining_features(1:options.max_features);
        fprintf('Limited to %d features based on max_features\n', options.max_features);
    end
    
    X_selected = X(:, remaining_features);
    feature_names_selected = feature_names(remaining_features);
    
    % Store selection parameters
    selection_params.method = 'correlation';
    selection_params.corr_matrix = corr_matrix;
    selection_params.removed_features = features_to_remove;
    selection_params.selected_indices = remaining_features;
    selection_params.threshold = options.corr_threshold;
end

function [X_selected, feature_names_selected, selection_params] = anova_based_selection(X, feature_names, options)
%ANOVA_BASED_SELECTION Select features based on ANOVA F-scores (placeholder)
    % For now, just return top features based on variance
    % (Real ANOVA would require target labels, but this is preprocessing)
    
    feature_vars = var(X);
    [~, var_ranking] = sort(feature_vars, 'descend');
    
    n_select = min(options.max_features, size(X, 2));
    selected_indices = var_ranking(1:n_select);
    
    X_selected = X(:, selected_indices);
    feature_names_selected = feature_names(selected_indices);
    
    selection_params.method = 'anova_variance';
    selection_params.feature_variances = feature_vars;
    selection_params.selected_indices = selected_indices;
    
    fprintf('Selected %d features based on variance ranking\n', n_select);
end

function display_engineering_summary(original_names, final_names, params)
%DISPLAY_ENGINEERING_SUMMARY Show feature engineering results
    fprintf('\n=== FEATURE ENGINEERING SUMMARY ===\n');
    fprintf('Original features: %d\n', length(original_names));
    fprintf('Final features: %d\n', length(final_names));
    
    if params.created_features
        fprintf('Engineered features: Created domain-specific features\n');
    end
    
    if params.selected_features
        fprintf('Feature selection: %s method\n', params.options.selection_method);
        if isfield(params.selection_params, 'removed_features')
            fprintf('Removed %d correlated features\n', length(params.selection_params.removed_features));
        end
    end
    
    fprintf('\nFinal feature set:\n');
    for i = 1:min(10, length(final_names))  % Show first 10 features
        fprintf('  %d. %s\n', i, final_names{i});
    end
    if length(final_names) > 10
        fprintf('  ... and %d more features\n', length(final_names) - 10);
    end
end
