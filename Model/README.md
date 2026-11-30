# HTS XGBoost model development

Split from `xgboostmodel_functions.py` into responsibility-based scripts.

## Files
1. `get_model_data.py` - load train/validation/test data, remove ID/leakage columns, split X/y.
2. `feature_encoding.py` - categorical one-hot encoding, target encoding, sparse matrices, class imbalance diagnostic.
3. `train_model.py` - XGBoost grid search using validation AUPRC and early stopping.
4. `model_io.py` - save/load trained model artifacts.
5. `thresholds.py` - global and group/county operating thresholds at 90% and 95% sensitivity.
6. `evaluate_model.py` - test performance, PR curve, confusion matrices, yield and county confidence intervals.
7. `feature_importance.py` - encoded and rolled-up feature importance.
8. `export_results.py` - Excel export of threshold tables.
9. `model_pipeline.py` - complete orchestration of all modules.

### Important correction
`model_pipeline.py` defaults `use_validation_thresholds_for_county_test=True`. Thresholds should be learned/frozen on validation data and then evaluated on test data. The source file defaulted this flag to False, which can derive county thresholds from test data and cause test leakage.

### Deliberately not invented
The attached source does not contain a standalone feature-selection algorithm or a substantive hyperparameter search beyond the supplied one-value grid. Therefore no artificial `feature_selection.py` or expanded tuning logic was added.
