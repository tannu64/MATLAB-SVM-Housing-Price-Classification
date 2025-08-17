# 02_SVM Housing Price Classification

## Project Overview
Transform Boston Housing regression into multi-class classification using Support Vector Machines (Linear, RBF, Polynomial).

## Dataset: Boston Housing (1970)
- **Source**: Boston Standard Metropolitan Statistical Area (SMSA) 
- **Samples**: 506 housing records
- **Features**: 13 attributes + 1 target (MEDV)
- **Task**: Predict price category from housing characteristics

### Features (13 total):
1. **CRIM** - per capita crime rate by town
2. **ZN** - proportion of residential land zoned for lots over 25,000 sq.ft
3. **INDUS** - proportion of non-retail business acres per town
4. **CHAS** - Charles River dummy variable (1 if bounds river, 0 otherwise)
5. **NOX** - nitric oxides concentration (parts per 10 million)
6. **RM** - average number of rooms per dwelling
7. **AGE** - proportion of owner-occupied units built prior to 1940
8. **DIS** - weighted distances to five Boston employment centers
9. **RAD** - index of accessibility to radial highways
10. **TAX** - full-value property-tax rate per $10,000
11. **PTRATIO** - pupil-teacher ratio by town
12. **B** - 1000(Bk - 0.63)² where Bk is proportion of blacks by town
13. **LSTAT** - % lower status of the population

### Target Classes:
- **Class 0 (Low)**: $5-17k (Bottom 33%)
- **Class 1 (Medium)**: $17-25k (Middle 33%)  
- **Class 2 (High)**: $25-50k (Top 33%)

## Project Structure
```
02_svm/
├── data_loader.m              # Load dataset, create classification target
├── preprocessing.m            # Missing values, outliers, scaling
├── feature_engineering.m      # Feature creation & selection
├── split_data.m              # Stratified train/val/test split
├── train_svm.m               # Train SVM models (Linear, RBF, Poly)
├── tune_hyperparams.m        # Grid search + cross-validation
├── evaluate_model.m          # Performance metrics & confusion matrices
├── visualize_results.m       # Plots & decision boundaries
├── predict_house_price.m     # Prediction for new data
├── main.m                    # Pipeline orchestrator
├── housing.csv               # Boston Housing dataset
└── results/                  # Saved models, plots, metrics
```

## Usage
```matlab
% Run complete pipeline
main()

% Individual prediction
features = [0.02731, 0.00, 7.07, 0, 0.469, 6.421, 78.9, 4.9671, 2, 242.0, 17.8, 396.90, 9.14];
[predicted_class, confidence] = predict_house_price(features);
```

## Expected Performance
- **Training Accuracy**: 85-92%
- **Test Accuracy**: 80-88%
- **Cross-validation**: 5-fold stratified
- **Support Vectors**: ~30-60% of training samples

## MATLAB Compatibility
- **Version**: MATLAB 2019a+
- **Toolboxes**: Statistics and Machine Learning Toolbox
