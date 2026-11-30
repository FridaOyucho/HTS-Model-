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
def load_tables(paths=PATHS):
    """Load eligibility, tests, xwalk and clients tables and print their shapes."""
    eligibility = pd.read_csv(paths["eligibility"], low_memory=False)
    tests = pd.read_csv(paths["tests"], low_memory=False)
    xwalk = pd.read_csv(paths["xwalk"], low_memory=False)
    clients = pd.read_csv(paths["clients"], low_memory=False)
    for name, df in [("eligibility", eligibility), ("tests", tests),
                     ("xwalk", xwalk), ("clients", clients)]:
        print_shape(df, name)
    return eligibility, tests, xwalk, clients
def prepare_tests(tests):
    """Keep POSITIVE/NEGATIVE results only, select columns, drop duplicates."""
    tests = tests.copy()
    if VERBOSE:
        display(tests.columns)
    tests[TARGET] = tests[TARGET].str.upper()
    tests = tests[tests[TARGET].isin(["POSITIVE", "NEGATIVE"])]
    tests = tests[TESTS_COLS].drop_duplicates(subset=KEYS)
    print_shape(tests, "tests")
    show_counts(tests, TARGET)
    return tests
def prepare_clients(clients):
    """Keep all client columns, remove duplicates on SiteCode + PatientPk."""
    if VERBOSE:
        display(clients.columns)
    clients = clients.drop_duplicates(subset=KEYS)
    print_shape(clients, "clients")
    return clients
def prepare_eligibility(eligibility, start=ELIGIBILITY_START, end=ELIGIBILITY_END):
    """Convert VisitDate, filter to the study window, select columns, drop duplicates."""
    eligibility = eligibility.copy()
    print(eligibility["VisitDate"].dtype)
    eligibility["VisitDate"] = pd.to_datetime(eligibility["VisitDate"].astype(str).str[:10])
    eligibility = eligibility[(eligibility["VisitDate"] >= start) &
                              (eligibility["VisitDate"] <= end)]
    print_shape(eligibility, "eligibility")
    eligibility = eligibility[ELIGIBILITY_COLS].drop_duplicates(subset=KEYS)
    print_shape(eligibility, "eligibility")
    return eligibility
def prepare_xwalk(xwalk):
    """Select facility crosswalk columns and drop duplicate MFL codes."""
    xwalk = xwalk[XWALK_COLS].drop_duplicates(subset=["MFL_Code"])
    print_shape(xwalk, "xwalk")
    return xwalk
def merge_tables(eligibility, clients, tests, xwalk):
    """Join eligibility + clients + tests on SiteCode/PatientPk, then add facility info."""
    merged = pd.merge(eligibility, clients, on=KEYS, how="left")
    merged = pd.merge(merged, tests, on=KEYS, how="left")
    merged = pd.merge(merged, xwalk, left_on=["SiteCode"], right_on=["MFL_Code"], how="left")
    print_shape(merged, "merged")
    return merged
def exclude_known_positives(hts):
    """Exclude records whose ResultOfHIV is already POSITIVE."""
    hts = hts.copy()
    hts["ResultOfHIV"] = hts["ResultOfHIV"].str.upper()
    hts = hts[hts["ResultOfHIV"] != "POSITIVE"]
    print_shape(hts, "HTS")
    return hts
def check_patient_disabled_vs_result(clients, tests):
    """Quick check kept from the original (index-aligned crosstab of clients vs tests).
    NOTE: this aligns on row index, not on SiteCode/PatientPk, so treat it as indicative
    only - the PatientDisabled positivity table in Stage 2 is the reliable one."""
    return pd.crosstab(clients["PatientDisabled"], tests[TARGET], dropna=False)
def report_high_missingness(hts, threshold=50):
    """Print variables with more than `threshold`% missing values."""
    missing_percent = hts.isnull().mean() * 100
    high_missing = missing_percent[missing_percent > threshold].sort_values(ascending=False)
    print(high_missing)
    return high_missing
def drop_high_missing_variables(hts, variables_to_drop=HIGH_MISSING_DROP):
    """Drop variables with very high missingness / no analytical use."""
    return hts.drop(columns=variables_to_drop, errors="ignore")
def run_stage1_combine_and_filter(paths=PATHS, download=False):
    """Run all of Stage 1 and save merged.csv and hts.csv."""
    eligibility, tests, xwalk, clients = load_tables(paths)
    tests = prepare_tests(tests)
    clients = prepare_clients(clients)
    eligibility = prepare_eligibility(eligibility)
    xwalk = prepare_xwalk(xwalk)

    merged = merge_tables(eligibility, clients, tests, xwalk)
    save_csv(merged, paths["merged"])

    hts = merged.copy()
    print_shape(hts, "hts")
    hts = exclude_known_positives(hts)
    report_high_missingness(hts)
    hts = drop_high_missing_variables(hts)
    save_csv(hts, paths["hts_raw"], download=download)
    return hts
