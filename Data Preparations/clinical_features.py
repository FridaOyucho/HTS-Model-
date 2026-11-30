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
def clean_pregnant(hts):
    """Pregnant: NR for <10 yrs, males, >50 yrs."""
    recode_yes_no(hts, "Pregnant", nr_rules=[
        lambda d: (d["Age"] < 10) & d["Pregnant"].notna(),
        lambda d: (d["Sex"].str.upper() == "M") & d["Pregnant"].notna(),
        lambda d: (d["Age"] > 50) & d["Pregnant"].notna(),
    ])
    show_counts(hts, "Pregnant")
    crosstab_check(hts, "Pregnant", "EMR")
    positivity_table(hts, "Pregnant")                  # low among pregnant women
    return hts
def clean_breastfeeding_mother(hts):
    """BreastfeedingMother: NR for <10 yrs, males, >50 yrs."""
    recode_yes_no(hts, "BreastfeedingMother", nr_rules=[
        lambda d: (d["Age"] < 10) & d["BreastfeedingMother"].notna(),
        lambda d: (d["Sex"].str.upper() == "M") & d["BreastfeedingMother"].notna(),
        lambda d: (d["Age"] > 50) & d["BreastfeedingMother"].notna(),
    ])
    show_counts(hts, "BreastfeedingMother")
    crosstab_check(hts, "BreastfeedingMother", "EMR")
    positivity_table(hts, "BreastfeedingMother")       # low among breastfeeding women
    return hts
def clean_tb_status(hts):
    """TBStatus: NOTBSIGNS / PRESUMED / CONFIRMED / NOTDONE."""
    show_counts(hts, "TBStatus")
    hts["TBStatus"] = hts["TBStatus"].str.upper().str.strip()
    show_counts(hts, "TBStatus")
    conditions = [
        hts["TBStatus"].eq("NO TB SIGNS"),
        hts["TBStatus"].eq("PRESUMED TB"),
        hts["TBStatus"].eq("TB CONFIRMED"),
        hts["TBStatus"].eq("TB SCREENING NOT DONE"),
    ]
    choices = ["NOTBSIGNS", "PRESUMED", "CONFIRMED", "NOTDONE"]
    hts["TBStatus"] = select_labels(hts, conditions, choices)
    show_counts(hts, "TBStatus")
    positivity_table(hts, "TBStatus")                  # highest in confirmed TB
    return hts
def clean_screened_tb(hts):
    """ScreenedTB: DECLINED / NO / YES."""
    show_counts(hts, "ScreenedTB")
    recode_yes_no(hts, "ScreenedTB")
    show_counts(hts, "ScreenedTB")
    positivity_table(hts, "ScreenedTB")
    return hts
def clean_currently_on_prep(hts):
    """CurrentlyOnPrep: NR if <15 yrs."""
    show_counts(hts, "CurrentlyOnPrep")
    recode_yes_no(hts, "CurrentlyOnPrep", nr_rules=[
        lambda d: (d["Age"] < 15) & d["CurrentlyOnPrep"].notna(),
    ])
    show_counts(hts, "CurrentlyOnPrep")
    positivity_table(hts, "CurrentlyOnPrep")
    return hts
def prep_by_sex(hts):
    """Proportion currently on PrEP within each sex."""
    return hts.groupby("Sex")["CurrentlyOnPrep"].value_counts(normalize=True).unstack(fill_value=0)
def service_flag(df, keyword):
    """YES if `keyword` appears in ReceivedServices, NO if services recorded but not keyword, else None."""
    return np.select(
        [df["ReceivedServices"].str.contains(rf"(?:^|,){keyword}(?:,|$)", na=False),
         df["ReceivedServices"].notna()],
        ["YES", "NO"],
        default=None,
    )
def clean_received_services(hts, services=("PREP", "PEP", "TB", "STI")):
    """Create ReceivedPREP / ReceivedPEP / ReceivedTB / ReceivedSTI binaries."""
    show_counts(hts, "ReceivedServices")
    hts["ReceivedServices"] = hts["ReceivedServices"].str.upper()
    for service in services:
        hts[f"Received{service}"] = service_flag(hts, service)
    for service in services:
        print(f"\n{service}")
        show_counts(hts, f"Received{service}")
    for service in services:
        positivity_table(hts, f"Received{service}")
    return hts
def check_services_consistency(hts):
    """Quick checks: PrEP services vs currently on PrEP; TB services vs TB status."""
    return (crosstab_check(hts, "ReceivedPREP", "CurrentlyOnPrep"),
            crosstab_check(hts, "ReceivedTB", "TBStatus"))
def clean_traditional_procedures(hts):
    """TraditionalProcedures: standardise to upper case."""
    show_counts(hts, "TraditionalProcedures")
    hts["TraditionalProcedures"] = hts["TraditionalProcedures"].str.upper()
    positivity_table(hts, "TraditionalProcedures")
    return hts
def clean_mothers_status(hts):
    """MothersStatus (asked of children only): NR for adults with no value."""
    show_counts(hts, "MothersStatus")
    hts["MothersStatus"] = hts["MothersStatus"].str.upper()
    ms = hts["MothersStatus"]
    conditions = [
        (hts["Age"] >= 15) & ms.isna(),
        ms.str.contains("POSITIVE", na=False),
        ms.str.contains("NEGATIVE", na=False),
        ms.str.contains("UNKNOWN", na=False),
    ]
    hts["MothersStatus"] = select_labels(hts, conditions, ["NR", "POSITIVE", "NEGATIVE", "UNKNOWN"])
    show_counts(hts, "MothersStatus")
    positivity_table(hts, "MothersStatus")
    return hts
