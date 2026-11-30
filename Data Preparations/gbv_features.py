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
def clean_experienced_violence_screening(hts):
    """ExperiencedViolenceScreening: NR if <9 yrs."""
    show_counts(hts, "ExperiencedViolenceScreening")
    recode_yes_no(hts, "ExperiencedViolenceScreening", as_str=True, nr_rules=[
        lambda d: (d["Age"] < 9) & d["ExperiencedViolenceScreening"].notna(),
    ])
    positivity_table(hts, "ExperiencedViolenceScreening")
    return hts
def gbv_proportion_tables(hts):
    """Row-normalised crosstabs of violence screening by sex, age and population type."""
    return {
        "by_sex": pd.crosstab(hts["Sex"], hts["ExperiencedViolenceScreening"], normalize="index"),
        "by_age": pd.crosstab(hts["Age"], hts["ExperiencedViolenceScreening"], normalize="index"),
        "by_population_type": pd.crosstab(hts["PopulationType"],
                                          hts["ExperiencedViolenceScreening"], normalize="index"),
    }
def clean_violence_screening_type(hts):
    """Create GBVSexual / GBVPhysical / GBVEmotional flags from ViolenceScreeningType."""
    hts["ViolenceScreeningType"] = hts["ViolenceScreeningType"].str.upper()
    vst = hts["ViolenceScreeningType"]
    for new_col, keyword in [("GBVSexual", "SEXUAL"),
                             ("GBVPhysical", "PHYSICAL"),
                             ("GBVEmotional", "EMOTIONAL")]:
        conditions = [
            vst.str.contains(keyword, na=False),
            hts["ExperiencedViolenceScreening"] == "NO",
            ~vst.isin(["NULL", "", "NAN"]),
        ]
        hts[new_col] = np.select(conditions, ["YES", "NO", "NAN"], default="NR")
    return hts
def check_gbv_consistency(hts):
    """Consistency checks between violence screening and the GBV type flags."""
    for flag in ["GBVEmotional", "GBVPhysical", "GBVSexual"]:
        crosstab_check(hts, "ExperiencedViolenceScreening", flag)

    n_no_gbv_but_flags = hts[
        (hts["ExperiencedViolenceScreening"].isna() | (hts["ExperiencedViolenceScreening"] == "NO")) &
        (hts["GBVEmotional"] == "YES") & (hts["GBVPhysical"] == "YES") & (hts["GBVSexual"] == "YES")
    ].shape[0]
    print("Number of individuals who did not experience GBV (or status is NA) "
          f"and GBV types are 'YES': {n_no_gbv_but_flags}")

    n_yes_no_type = hts[
        (hts["ExperiencedViolenceScreening"] == "YES") &
        (hts["GBVEmotional"] != "YES") & (hts["GBVPhysical"] != "YES") & (hts["GBVSexual"] != "YES")
    ].shape[0]
    print("Number of individuals who experienced GBV but did not report any "
          f"specific GBV type: {n_yes_no_type}")
    return n_no_gbv_but_flags, n_yes_no_type
def report_gbv_positivity(hts):
    """Positivity tables for violence screening and each GBV type."""
    return {col: positivity_table(hts, col)
            for col in ["ExperiencedViolenceScreening", "GBVEmotional", "GBVSexual", "GBVPhysical"]}
