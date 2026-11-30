import random
import pickle
import numpy as np
import pandas as pd
try:
    from IPython.display import display
except ImportError:
    def display(obj): print(obj)

VERBOSE=True
SEED=2231
KEYS=["SiteCode","PatientPk"]
TARGET="FinalTestResult"
ELIGIBILITY_START="2025-04-01"
ELIGIBILITY_END="2026-06-30"
PATHS = {
    "eligibility": "eligibility.csv",
    "tests": "tests.csv",
    "xwalk": "ActiveEMRSites_07152026.csv",
    "clients": "clients.csv",
    "merged": "merged.csv",
    "hts_raw": "hts.csv",                 # output of Stage 1 / input of Stage 2
    "hts_cleaned": "hts_cleaned.csv",     # output of Stage 2 / input of Stage 3
    "gis": "gis_features_iit.rds",
}

TESTS_COLS = ["SiteCode", "PatientPk", "EverTestedForHiv", "MonthsSinceLastTest",
              "FinalTestResult", "ClientTestedAs", "CoupleDiscordant",
              "PriorityPopulationType"]

ELIGIBILITY_COLS = [
    "SiteCode", "PatientPk", "VisitDate", "PopulationType", "KeyPopulation",
    "PriorityPopulation", "IsHealthWorker", "RelationshipWithContact",
    "TestedHIVBefore", "ResultOfHIV", "EverHadSex", "SexuallyActive",
    "NewPartner", "PartnerHIVStatus", "MultiplePartners", "NumberOfPartners",
    "AlcoholSex", "MoneySex", "CondomBurst", "UnknownStatusPartner",
    "KnownStatusPartner", "Pregnant", "BreastfeedingMother",
    "ExperiencedViolenceScreening", "CurrentlyOnPrep", "TraditionalProcedures",
    "MothersStatus", "ResultOfHIVSelf", "ScreenedTB", "TBStatus",
    "ReceivedServices", "ViolenceScreeningType", "Disability", "DisabilityType",
]

XWALK_COLS = ["MFL_Code", "Facility_Name", "County", "SubCounty", "Owner",
              "Latitude", "Longitude", "SDP", "SDP_Agency", "EMR", "Project",
              "KEPH_Level", "Ward"]

HIGH_MISSING_DROP = ["Project", "SDP_Agency", "Owner", "Disability",
                     "DisabilityType", "RelationshipWithContact"]

FINAL_DROP_COLS = [
    "Dob", "DOB", "present", "cohort", "VDate", "CurrentlyOnPep",
    "DateTestedProvider", "Disability", "DisabilityType", "LoadDate_x",
    "KMPDC_reg_no", "ReceivedPEP", "EMR_Status", "HTS_Use", "HTS_Deployment",
    "Project", "LoadDate_y", "InfrastructureType", "PriorityPopulation-grouped",
    "PriorityPopulation_grouped", "PriorityPopulation-group",
    "PriorityPopulation_group", "TBStatus-grouped", "ScreenedTB..",
    "KEPH_Level", "Ward",
]

VARIANCE_CHECK_COLS = [
    "PopulationType", "KeyPopulation", "PriorityPopulation", "IsHealthWorker",
    "RelationshipWithContact", "TestedHIVBefore", "ResultOfHIV", "EverHadSex",
    "SexuallyActive", "NewPartner", "PartnerHIVStatus", "MultiplePartners",
    "NumberOfPartners", "AlcoholSex", "MoneySex", "CondomBurst",
    "UnknownStatusPartner", "KnownStatusPartner", "Pregnant",
    "BreastfeedingMother", "ExperiencedViolenceScreening", "CurrentlyOnPrep",
    "TraditionalProcedures", "MothersStatus", "ResultOfHIVSelf", "ScreenedTB",
    "TBStatus", "ReceivedServices", "ViolenceScreeningType", "Sex",
    "MaritalStatus", "PatientDisabled", "EverTestedForHiv",
    "MonthsSinceLastTest", "FinalTestResult", "PriorityPopulationType",
    "CoupleDiscordant", "Age", "ReceivedPREP", "ReceivedTB", "ReceivedSTI",
    "GBVSexual", "GBVPhysical", "GBVEmotional", "dayofweek",
]



def print_shape(df, name):
    """Print the row/column count of a table."""
    rows, cols = df.shape
    print(f"There are {rows} rows and {cols} columns in the {name} table")
def show_counts(df, col):
    """Display value counts (incl. NaN) for a column when VERBOSE."""
    if VERBOSE:
        display(df[col].value_counts(dropna=False))
def positivity_table(df, by, show=True):
    """Crosstab of `by` (a column or list of columns) against the test result,
    with a PositivityRate (%) column."""
    index = df[by] if isinstance(by, str) else [df[c] for c in by]
    tab = pd.crosstab(index, df[TARGET], dropna=False)
    tab["PositivityRate"] = tab["POSITIVE"] / (tab["POSITIVE"] + tab["NEGATIVE"]) * 100
    if show and VERBOSE:
        display(tab)
    return tab
def crosstab_check(df, row_col, col_col, show=True, **kwargs):
    """Simple crosstab between two columns (used for quick consistency checks)."""
    tab = pd.crosstab(df[row_col], df[col_col], dropna=False, **kwargs)
    if show and VERBOSE:
        display(tab)
    return tab
def select_labels(df, conditions, choices):
    """np.select wrapper: unmatched rows become NaN (the original 'None' -> NaN pattern)."""
    out = np.select(conditions, choices, default="None")
    return pd.Series(out, index=df.index).replace({"None": np.nan})
def recode_yes_no(df, col, nr_rules=(), allow_declined=True,
                  yes_label="YES", no_label="NO", as_str=False):
    """
    Shared recoding used by most YES/NO screening questions.

    Order of rules (first match wins, same as the original np.select blocks):
        DECLINED TO ANSWER -> DECLINED
        each rule in nr_rules (callables taking df) -> NR
        YES -> YES
        NO  -> NO
        anything else -> NaN
    """
    df[col] = df[col].astype(str).str.upper() if as_str else df[col].str.upper()
    conditions, choices = [], []
    if allow_declined:
        conditions.append(df[col].eq("DECLINED TO ANSWER"))
        choices.append("DECLINED")
    for rule in nr_rules:
        conditions.append(rule(df))
        choices.append("NR")
    conditions += [df[col].eq("YES"), df[col].eq("NO")]
    choices += [yes_label, no_label]
    df[col] = select_labels(df, conditions, choices)
    return df
def count_yes_without_sex(df, col):
    """Count rows where `col` is YES but EverHadSex is NO (consistency check)."""
    n = df[(df[col] == "YES") & (df["EverHadSex"] == "NO")].shape[0]
    print(f"Number of rows where {col} is 'YES' and EverHadSex is 'NO': {n}")
    return n
def save_csv(df, path, download=False):
    """Save a DataFrame to CSV; optionally trigger a Colab download."""
    df.to_csv(path, index=False)
    if download:
        download_file(path)
def download_file(path):
    """Download a file in Google Colab (no-op elsewhere)."""
    try:
        from google.colab import files
        files.download(path)
    except ImportError:
        print(f"(Not running in Colab - file saved locally as {path})")
def load_cleaned_data(path=PATHS["hts_cleaned"]):
    """Load the cleaned HTS dataset produced by Stage 2."""
    return pd.read_csv(path, low_memory=False)
def load_gis_features(path=PATHS["gis"]):
    """Read the GIS .rds file (needs: pip install pyreadr), drop lat/long and duplicates,
    and mean-impute numeric GIS columns."""
    import pyreadr
    gis = pyreadr.read_r(path)[None]
    if VERBOSE:
        display(gis.head())
    gis = gis.drop(columns=[c for c in ["Latitude", "Longitude"] if c in gis.columns])
    gis = gis.drop_duplicates(subset=["FacilityCode"], keep="first")
    numeric_cols = gis.select_dtypes(include=np.number).columns
    gis[numeric_cols] = gis[numeric_cols].fillna(gis[numeric_cols].mean())
    return gis
def join_gis_features(hts, gis):
    """Inner-join GIS variables on SiteCode = FacilityCode."""
    hts = hts.copy()
    hts["SiteCode"] = hts["SiteCode"].astype(str)
    hts = pd.merge(hts, gis, left_on="SiteCode", right_on="FacilityCode", how="inner")
    hts = hts.replace("", np.nan)
    print_shape(hts, "hts (after joining GIS variables)")
    return hts
def set_random_seeds(seed=SEED):
    """Set Python and NumPy seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
def split_train_val_test(hts, seed=SEED):
    """Stratified 60/20/20 train/validation/test split on the target."""
    train, temp = train_test_split_stratified(hts, test_size=0.4, seed=seed)
    val, test = train_test_split_stratified(temp, test_size=0.5, seed=seed)
    return train, val, test
def train_test_split_stratified(df, test_size, seed=SEED):
    """Thin wrapper around sklearn's train_test_split, stratified on the target."""
    from sklearn.model_selection import train_test_split
    return train_test_split(df, test_size=test_size, stratify=df[TARGET], random_state=seed)
def build_sparse_datasets(train, val, test):
    """Sparse versions keep missing values missing (e.g. for XGBoost)."""
    sparse = {"sparse_train": train.copy(), "sparse_val": val.copy(), "sparse_test": test.copy()}
    print("Sparse:")
    for name, df in sparse.items():
        print(f"  {name} shape: {df.shape}")
    return sparse
def save_sparse_datasets(sparse, download=False):
    """Save each sparse dataset to CSV and the dictionary to sparse_dict.pkl."""
    for name, df in sparse.items():
        save_csv(df, f"{name}.csv", download=download)
    with open("sparse_dict.pkl", "wb") as f:
        pickle.dump(sparse, f)
    if download:
        download_file("sparse_dict.pkl")
def identify_imputation_columns(hts, first_block=slice(0, 35), second_block=slice(36, 48),
                                present_threshold=50):
    """Split columns into those to impute (>50% present, some missing) and those to label
    MISSING (>50% missing). The default column slices follow the original script;
    adjust them if your column layout changes."""
    cols_to_impute, cols_to_unknown = [], []
    columns = list(hts.columns[first_block]) + list(hts.columns[second_block])
    for col in columns:
        percent_present = hts[col].notna().mean() * 100
        percent_missing = hts[col].isna().mean() * 100
        if percent_present > present_threshold and hts[col].isna().any():
            cols_to_impute.append(col)
        if percent_missing > present_threshold:
            cols_to_unknown.append(col)
    print(f"\nColumns to impute: {cols_to_impute}")
    print(f"Columns to label as unknown: {cols_to_unknown}")
    return cols_to_impute, cols_to_unknown
def mode_excluding_nr(series):
    """Most frequent value ignoring 'NR' and NaN (returns None if nothing valid)."""
    valid_values = series[(series != "NR") & (series.notna())]
    if valid_values.empty:
        return None
    return valid_values.mode().iloc[0]
def impute_with_train_mode(train_df, val_df, test_df, cols_to_impute):
    """Fill missing values with the TRAIN mode (no leakage) in all three sets."""
    for col in cols_to_impute:
        mode_value = mode_excluding_nr(train_df[col])
        if mode_value is None:
            print(f"Skipping {col}: no valid mode found")
            continue
        for df in (train_df, val_df, test_df):
            df[col] = df[col].fillna(mode_value)
    return train_df, val_df, test_df
def label_sparse_columns_missing(dfs, cols_to_unknown):
    """For very sparse columns, label missing values as 'MISSING'."""
    for col in cols_to_unknown:
        for df in dfs:
            df[col] = df[col].fillna("MISSING")
    return dfs
def add_missing_indicators(simple_df, sparse_df, sparse_cols):
    """Append *_bin flags (1 = value present, 0 = missing) for columns that had missingness
    in the sparse TRAIN set."""
    flags = sparse_df[sparse_cols].notna().astype(int)
    flags.columns = [f"{col}_bin" for col in sparse_cols]
    return pd.concat([simple_df, flags], axis=1)
def build_simple_datasets(hts, train, val, test, sparse):
    """Create the simple-imputed train/val/test datasets with missingness indicators."""
    cols_to_impute, cols_to_unknown = identify_imputation_columns(hts)

    train_simple, val_simple, test_simple = train.copy(), val.copy(), test.copy()
    train_simple, val_simple, test_simple = impute_with_train_mode(
        train_simple, val_simple, test_simple, cols_to_impute)
    label_sparse_columns_missing([train_simple, val_simple, test_simple], cols_to_unknown)

    sparse_cols = sparse["sparse_train"].columns[sparse["sparse_train"].isna().any()].tolist()
    train_simple = add_missing_indicators(train_simple, sparse["sparse_train"], sparse_cols)
    val_simple = add_missing_indicators(val_simple, sparse["sparse_val"], sparse_cols)
    test_simple = add_missing_indicators(test_simple, sparse["sparse_test"], sparse_cols)
    return train_simple, val_simple, test_simple
def save_simple_datasets(train_simple, val_simple, test_simple, download=False):
    """Save the simple-imputed datasets to CSV."""
    save_csv(train_simple, "train_simple.csv", download=download)
    save_csv(val_simple, "val_simple.csv", download=download)
    save_csv(test_simple, "test_simple.csv", download=download)
def run_stage3_impute_and_split(hts=None, paths=PATHS, download=False):
    """Run all of Stage 3: load cleaned data, join GIS, split, build sparse and simple datasets."""
    if hts is None:
        hts = load_cleaned_data(paths["hts_cleaned"])
    gis = load_gis_features(paths["gis"])
    hts = join_gis_features(hts, gis)

    set_random_seeds()
    train, val, test = split_train_val_test(hts)

    sparse = build_sparse_datasets(train, val, test)
    save_sparse_datasets(sparse, download=download)

    train_simple, val_simple, test_simple = build_simple_datasets(hts, train, val, test, sparse)
    save_simple_datasets(train_simple, val_simple, test_simple, download=download)
    return sparse, (train_simple, val_simple, test_simple)
