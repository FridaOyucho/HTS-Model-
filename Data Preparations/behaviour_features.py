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
def clean_new_partner(hts):
    """NewPartner: NR if never had sex or <15 yrs. Also standardises EverHadSex to upper case
    (needed by this and the following sexual-behaviour variables)."""
    hts["EverHadSex"] = hts["EverHadSex"].str.upper()
    recode_yes_no(hts, "NewPartner", nr_rules=[
        lambda d: d["EverHadSex"].eq("NO"),
        lambda d: (d["Age"] < 15) & d["NewPartner"].notna(),
    ])
    show_counts(hts, "NewPartner")
    positivity_table(hts, "NewPartner")
    return hts
def check_sexually_active_vs_new_partner(hts):
    """Review check: sexually-inactive clients who report a new partner."""
    sa = hts["SexuallyActive"].astype(str).str.upper()
    tab = pd.crosstab(sa, hts["NewPartner"])
    if VERBOSE:
        display(tab)
    return tab
def clean_multiple_partners(hts):
    """MultiplePartners: NR if never had sex or <15 yrs."""
    recode_yes_no(hts, "MultiplePartners", allow_declined=False, nr_rules=[
        lambda d: d["EverHadSex"].eq("NO"),
        lambda d: (d["Age"] < 15) & d["MultiplePartners"].notna(),
    ])
    show_counts(hts, "MultiplePartners")
    positivity_table(hts, "MultiplePartners")
    return hts
def check_multiple_partners_vs_sexually_active(hts):
    """Review check: MultiplePartners = YES but SexuallyActive = NO, plus cohort breakdown."""
    sa = hts["SexuallyActive"].astype(str).str.upper()
    n = ((hts["MultiplePartners"] == "YES") & (sa == "NO")).sum()
    print(f"Number of rows where MultiplePartners is 'YES' and SexuallyActive is 'NO': {n}")
    tab = pd.crosstab(index=[hts["cohort"], hts["MultiplePartners"]],
                      columns=sa, margins=True, dropna=False)
    if VERBOSE:
        display(tab)
    return n, tab
def clean_money_sex(hts):
    """MoneySex: NR if <15 yrs or never had sex."""
    recode_yes_no(hts, "MoneySex", nr_rules=[
        lambda d: (d["Age"] < 15) & d["MoneySex"].notna(),
        lambda d: d["EverHadSex"].eq("NO"),
    ])
    show_counts(hts, "MoneySex")
    positivity_table(hts, "MoneySex")
    count_yes_without_sex(hts, "MoneySex")
    return hts
def clean_alcohol_sex(hts):
    """AlcoholSex: ALWAYS / SOMETIMES / NEVER, NR if <15 yrs or never had sex."""
    show_counts(hts, "AlcoholSex")
    hts["AlcoholSex"] = hts["AlcoholSex"].str.upper()
    conditions = [
        hts["AlcoholSex"].eq("DECLINED TO ANSWER"),
        (hts["Age"] < 15) & hts["AlcoholSex"].notna(),
        hts["EverHadSex"].eq("NO"),
        hts["AlcoholSex"].eq("ALWAYS"),
        hts["AlcoholSex"].eq("SOMETIMES"),
        hts["AlcoholSex"].eq("NOT AT ALL"),
    ]
    choices = ["DECLINED", "NR", "NR", "ALWAYS", "SOMETIMES", "NEVER"]
    hts["AlcoholSex"] = select_labels(hts, conditions, choices)
    show_counts(hts, "AlcoholSex")
    positivity_table(hts, "AlcoholSex")
    return hts
def clean_condom_burst(hts):
    """CondomBurst: NR if <=9 yrs or never had sex."""
    show_counts(hts, "CondomBurst")
    recode_yes_no(hts, "CondomBurst", nr_rules=[
        lambda d: (d["Age"] <= 9) & d["CondomBurst"].notna(),
        lambda d: d["EverHadSex"].eq("NO"),
    ])
    show_counts(hts, "CondomBurst")
    positivity_table(hts, "CondomBurst")
    count_yes_without_sex(hts, "CondomBurst")
    return hts
def clean_ever_had_sex(hts):
    """EverHadSex: NR if <15 yrs, otherwise YES / NO."""
    show_counts(hts, "EverHadSex")
    hts["EverHadSex"] = hts["EverHadSex"].str.upper()
    conditions = [
        hts["Age"] < 15,
        hts["EverHadSex"].str.contains("YES", na=False),
        hts["EverHadSex"].str.contains("NO", na=False),
    ]
    hts["EverHadSex"] = select_labels(hts, conditions, ["NR", "YES", "NO"])
    show_counts(hts, "EverHadSex")
    positivity_table(hts, "EverHadSex")
    return hts
def clean_sexually_active(hts):
    """SexuallyActive: NR if <15 yrs."""
    show_counts(hts, "SexuallyActive")
    recode_yes_no(hts, "SexuallyActive", as_str=True, nr_rules=[
        lambda d: (d["Age"] < 15) & d["SexuallyActive"].notna(),
    ])
    show_counts(hts, "SexuallyActive")
    # missing values become the string 'NAN' here, matching the original behaviour
    hts["SexuallyActive"] = hts["SexuallyActive"].astype(str).str.upper()
    positivity_table(hts, "SexuallyActive")
    return hts
