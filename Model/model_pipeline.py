"""Orchestrates HTS XGBoost model development.

This replaces the monolithic run_pipeline by composing the focused modules.
"""
import os
from .get_model_data import DATA_PATHS, COLS_TO_DROP, load_datasets, drop_columns, report_dtypes, cast_string_columns_to_object, split_features_target, print_unique_counts
from .feature_encoding import encode_features, describe_sparse_matrix, encode_target, compute_scale_pos_weight
from .train_model import train_xgboost_grid
from .model_io import save_models, load_models
from .thresholds import evaluate_default_threshold, find_operating_points, freeze_thresholds, build_global_thresholds_df, thresholds_by_group, county_thresholds_validation, build_county_threshold_table
from .evaluate_model import report_test_performance, test_positivity_and_yield, plot_pr_curve, plot_confusion_matrix, build_scored_frame, check_scored_frame, evaluate_county_performance, plot_county_ci
from .feature_importance import summarize_feature_importance
from .export_results import save_results_to_excel

def run_pipeline(data_paths=DATA_PATHS, save_and_download_models=True, load_saved_models=False, saved_xgb_path="xgb_model (1).pkl", saved_best_path="best_model (1).pkl", use_validation_thresholds_for_county_test=True, download_excel=True):
    datasets=cast_string_columns_to_object(drop_columns(load_datasets(data_paths), COLS_TO_DROP))
    report_dtypes(datasets)
    X_train,y_train,X_val,y_val,X_test,y_test=split_features_target(datasets)
    print_unique_counts(X_train)
    encoder,X_train_enc,X_val_enc,X_test_enc,_=encode_features(X_train,X_val,X_test)
    describe_sparse_matrix(X_train_enc)
    _,y_train_enc,y_val_enc,y_test_enc=encode_target(y_train,y_val,y_test)
    compute_scale_pos_weight(y_train_enc)
    best_model,last_model,best_params,best_score,results_df=train_xgboost_grid(X_train_enc,y_train_enc,X_val_enc,y_val_enc)
    if save_and_download_models:
        save_models({"xgb_modelupdated.pkl":last_model,"best_modelupdated.pkl":best_model})
    if load_saved_models:
        last_model,best_model=load_models(saved_xgb_path,saved_best_path)
    evaluate_default_threshold(best_model,X_val_enc,y_val_enc)
    y_val_prob=best_model.predict_proba(X_val_enc)[:,1]
    operating=find_operating_points(y_val_enc,y_val_prob)
    threshold_90,threshold_95=freeze_thresholds(operating)
    global_thresholds_df=build_global_thresholds_df(operating)
    y_test_prob=best_model.predict_proba(X_test_enc)[:,1]
    report_test_performance(y_test_enc,y_test_prob,threshold_90,"90%")
    report_test_performance(y_test_enc,y_test_prob,threshold_95,"95%")
    y_pred_90,y_pred_95=plot_pr_curve(y_test_enc,y_test_prob,threshold_90,threshold_95)
    plot_confusion_matrix(y_test_enc,y_pred_90,"Confusion Matrix - 90% Sensitivity Target","Blues")
    plot_confusion_matrix(y_test_enc,y_pred_95,"Confusion Matrix - 95% Sensitivity Target","Greens")
    test_positivity_and_yield(y_test_enc,y_test_prob,[(0.90,threshold_90),(0.95,threshold_95)])
    importance_df,feature_summary=summarize_feature_importance(encoder,best_model)
    val_data=build_scored_frame(datasets["sparse_val"],y_val_enc,best_model,X_val_enc)
    check_scored_frame(val_data,X_val_enc,y_val_enc)
    sex_thresholds_df=thresholds_by_group(val_data,"Sex")
    population_thresholds_df=thresholds_by_group(val_data,"PopulationType")
    county_thresholds_df=county_thresholds_validation(val_data,threshold_90,threshold_95)
    test_data=build_scored_frame(datasets["sparse_test"],y_test_enc,best_model,X_test_enc)
    threshold_source=val_data if use_validation_thresholds_for_county_test else test_data
    thr_table,global_thr=build_county_threshold_table(threshold_source)
    test_data,perf=evaluate_county_performance(test_data,thr_table,global_thr)
    plot_county_ci(perf,test_data)
    save_results_to_excel({"Global_Thresholds":global_thresholds_df,"Sex_Thresholds":sex_thresholds_df,"PopulationType_Thresholds":population_thresholds_df,"County_Thresholds":county_thresholds_df},download=download_excel)
    return {"best_model":best_model,"best_params":best_params,"best_score":best_score,"results_df":results_df,"encoder":encoder,"thresholds":{"90":threshold_90,"95":threshold_95},"feature_summary":feature_summary,"sex_thresholds":sex_thresholds_df,"population_thresholds":population_thresholds_df,"county_thresholds":county_thresholds_df,"county_perf":perf}
