"""Apply the real HTS data-preparation functions used during model development."""
import numpy as np
import pandas as pd

from data_prep.dem_features import (
    add_age_features, clean_sex, clean_marital_status, clean_population_type,
    clean_key_population, clean_priority_population, fix_population_type,
    clean_is_health_worker, clean_patient_disabled,
)
from data_prep.hiv_testing_history import clean_tested_hiv_before, clean_months_since_last_test
from data_prep.clinical_features import (
    clean_pregnant, clean_breastfeeding_mother, clean_tb_status, clean_screened_tb,
    clean_currently_on_prep, clean_received_services, clean_traditional_procedures,
    clean_mothers_status,
)
from data_prep.behaviour_features import (
    clean_new_partner, clean_multiple_partners, clean_money_sex, clean_alcohol_sex,
    clean_condom_burst, clean_ever_had_sex, clean_sexually_active,
)
from data_prep.partner_features import (
    clean_partner_hiv_status, clean_unknown_status_partner, clean_known_status_partner,
)
from data_prep.gbv_features import clean_experienced_violence_screening, clean_violence_screening_type
from data_prep.time_features import add_day_of_week
from data_prep.finalize_data import drop_unneeded_columns
from model.get_model_data import COLS_TO_DROP


def run_feature_engineering(data):
    """Reproduce Stage 2 feature engineering without outcome-dependent reporting.

    GIS variables are not recreated or joined here. The function retains GIS fields
    that are already present in the incoming dataset.
    """
    hts = data.copy()
    steps = [
        add_age_features, clean_sex, clean_marital_status,
        clean_pregnant, clean_breastfeeding_mother,
        clean_tested_hiv_before, clean_months_since_last_test,
        clean_new_partner, clean_multiple_partners, clean_money_sex,
        clean_alcohol_sex, clean_condom_burst,
        clean_partner_hiv_status, clean_unknown_status_partner, clean_known_status_partner,
        clean_population_type, clean_key_population, clean_priority_population,
        fix_population_type, clean_is_health_worker,
        clean_tb_status, clean_screened_tb,
        clean_experienced_violence_screening, clean_violence_screening_type,
        clean_patient_disabled, clean_currently_on_prep, clean_received_services,
        clean_ever_had_sex, clean_sexually_active,
        clean_traditional_procedures, clean_mothers_status, add_day_of_week,
        drop_unneeded_columns,
    ]
    for function in steps:
        hts = function(hts)
    return hts


def cast_string_columns_to_object(data):
    result = data.copy()
    columns = result.select_dtypes(include=["string"]).columns
    result[columns] = result[columns].astype("object")
    return result


def remove_non_model_columns(data):
    """Use the same exclusion list as model development."""
    return data.drop(columns=[c for c in COLS_TO_DROP if c in data.columns], errors="ignore")


def align_model_features(data, expected_columns, strict=False):
    expected_columns = list(expected_columns)
    missing = [c for c in expected_columns if c not in data.columns]
    unexpected = [c for c in data.columns if c not in expected_columns]
    if strict and missing:
        raise ValueError(f"Missing model features: {missing}")
    aligned = data.copy()
    for column in missing:
        aligned[column] = np.nan
    aligned = aligned.reindex(columns=expected_columns)
    return aligned, {"missing_features": missing, "unexpected_features": unexpected}


def prepare_model_features(data, expected_columns, input_is_engineered=False, strict=False):
    engineered = data.copy() if input_is_engineered else run_feature_engineering(data)
    features = cast_string_columns_to_object(remove_non_model_columns(engineered))
    return align_model_features(features, expected_columns, strict=strict)
