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
def load_hts_raw(path=PATHS["hts_raw"]):
    """Load the Stage 1 output (rename to match if Colab added a suffix, e.g. 'hts (4).csv')."""
    hts = pd.read_csv(path, low_memory=False)
    print_shape(hts, "hts")
    return hts
def add_age_features(hts):
    """Create VDate, DOB, Age (years); keep 0 < Age < 100; add Adult/Child cohort."""
    hts = hts.copy()
    hts["VDate"] = pd.to_datetime(hts["VisitDate"].astype(str).str[:10])
    hts["DOB"] = pd.to_datetime(hts["Dob"].astype(str).str[:10], errors="coerce")
    hts["Age"] = (hts["VDate"] - hts["DOB"]).dt.days // 365
    hts = hts[(hts["Age"] > 0) & (hts["Age"] < 100)].copy()
    hts["cohort"] = np.where(hts["Age"] >= 15, "Adult", "Child")
    print_shape(hts, "hts (after age filtering)")
    return hts
def clean_sex(hts):
    """Standardise Sex to M / F and show positivity by sex."""
    hts["Sex"] = (hts["Sex"].astype(str).str.upper()
                  .str.replace("FEMALE", "F").str.replace("MALE", "M"))
    positivity_table(hts, "Sex")           # positivity is higher in males
    return hts
def clean_marital_status(hts):
    """Group MaritalStatus into MINOR / UNKNOWN / DIVORCED / POLYGAMOUS / SINGLE / MARRIED / WIDOWED."""
    hts["MaritalStatus"] = hts["MaritalStatus"].str.upper().replace("OTHER", "UNKNOWN")
    ms = hts["MaritalStatus"]
    conditions = [
        (hts["Age"] < 15) & ms.notna(),
        ms.eq("UNKNOWN"),
        ms.isin(["DIVORCED", "SEPARATED"]),
        ms.eq("MARRIED POLYGAMOUS"),
        ms.isin(["SINGLE", "NO"]),
        ms.isin(["MARRIED MONOGAMOUS", "COHABITING", "YES"]),
        ms.eq("WIDOWED"),
    ]
    choices = ["MINOR", "UNKNOWN", "DIVORCED", "POLYGAMOUS", "SINGLE", "MARRIED", "WIDOWED"]
    hts["MaritalStatus"] = select_labels(hts, conditions, choices)
    show_counts(hts, "MaritalStatus")
    positivity_table(hts, "MaritalStatus")             # higher in divorced/widowed
    positivity_table(hts, ["EMR", "MaritalStatus"])    # distribution of missing values by EMR
    crosstab_check(hts, "MaritalStatus", "EverHadSex")
    return hts
def clean_population_type(hts):
    """PopulationType: NA fill, merge Vulnerable into Key Population, relabel GP / KP / PRIORITY."""
    hts["PopulationType"] = hts["PopulationType"].fillna("NA")
    show_counts(hts, "PopulationType")
    hts["PopulationType"] = hts["PopulationType"].replace("Vulnerable Population", "Key Population")
    hts["PopulationType"] = hts["PopulationType"].str.upper()
    mapping = {"GENERAL POPULATION": "GP", "KEY POPULATION": "KP",
               "PRIORITY POPULATION": "PRIORITY"}
    hts["PopulationType"] = hts["PopulationType"].replace(mapping)
    show_counts(hts, "PopulationType")
    return hts
def clean_key_population(hts):
    """KeyPopulation: FSW / MSM / PRISONER / PWID (incl. OTHER); NR if not KP or <15 yrs."""
    show_counts(hts, "KeyPopulation")
    hts["KeyPopulation"] = hts["KeyPopulation"].str.upper()
    kp = hts["PopulationType"] == "KP"
    kpop = hts["KeyPopulation"]
    conditions = [
        hts["PopulationType"] != "KP",
        (hts["Age"] < 15) & kpop.notna(),
        kp & kpop.eq("FEMALE SEX WORKER"),
        kp & kpop.str.contains("MEN WHO HAVE SEX WITH MEN", na=False),
        kp & kpop.str.contains("PEOPLE IN PRISON AND OTHER CLOSED SETTINGS", na=False),
        kp & kpop.str.contains("PEOPLE WHO INJECT DRUGS|OTHER", na=False),
    ]
    choices = ["NR", "NR", "FSW", "MSM", "PRISONER", "PWID"]
    hts["KeyPopulation"] = select_labels(hts, conditions, choices)
    show_counts(hts, "KeyPopulation")
    positivity_table(hts, "KeyPopulation")             # higher in MSM
    return hts
def clean_priority_population(hts):
    """PriorityPopulation: grouped into FISHERMEN / AGYW / PRISONERS / TRUCKDRIVERS /
    MILITARY / OTHER; NR if not PRIORITY or <15 yrs.
    (Uses the final, more granular version of the two passes in the original script.)"""
    show_counts(hts, "PriorityPopulation")
    hts["PriorityPopulation"] = hts["PriorityPopulation"].str.upper().str.strip()
    pp = hts["PriorityPopulation"]
    is_priority = hts["PopulationType"] == "PRIORITY"

    mapping = {
        "FISHER FOLK": "FISHERMEN",
        "ADOLESCENT AND YOUNG GIRLS": "AGYW",
        "YOUNG WOMEN AGED 15-24 YEARS": "AGYW",
        "PRISONER": "PRISONERS",
        "TRUCK DRIVER": "TRUCKDRIVERS",
        "MILITARY AND OTHER UNIFORMED SERVICES": "MILITARY",
        "FAMILIES AND CHILDREN LIVING ON THE STREETS": "OTHER",
        "PEOPLE WHO ABUSE ALCOHOL AND OTHER DRUGS": "OTHER",
        "SERVICE MEN AND WOMEN AND THEIR FAMILIES": "OTHER",
        "WIDOWS AND WIDOWERES": "OTHER",
        "OTHERS": "OTHER",
        "ORPHANS AND VULNERABLE CHILDREN": "OTHER",
    }
    conditions = [~is_priority, (hts["Age"] < 15) & pp.notna()]
    choices = ["NR", "NR"]
    for raw_label, new_label in mapping.items():
        conditions.append(is_priority & pp.eq(raw_label))
        choices.append(new_label)
    hts["PriorityPopulation"] = select_labels(hts, conditions, choices)
    show_counts(hts, "PriorityPopulation")
    crosstab_check(hts, "PriorityPopulation", TARGET)
    return hts
def fix_population_type(hts):
    """Re-derive PopulationType: GP if both KP and Priority are NR, else KP, else PRIORITY."""
    conditions = [
        (hts["KeyPopulation"] == "NR") & (hts["PriorityPopulation"] == "NR"),
        hts["KeyPopulation"] != "NR",
        hts["PriorityPopulation"] != "NR",
    ]
    choices = ["GP", "KP", "PRIORITY"]
    hts["PopulationType"] = np.select(conditions, choices, default=hts["PopulationType"])
    show_counts(hts, "PopulationType")
    return hts
def clean_is_health_worker(hts):
    """IsHealthWorker: NR if <17 yrs."""
    show_counts(hts, "IsHealthWorker")
    recode_yes_no(hts, "IsHealthWorker", allow_declined=False, nr_rules=[
        lambda d: (d["Age"] < 17) & d["IsHealthWorker"].notna(),
    ])
    show_counts(hts, "IsHealthWorker")
    positivity_table(hts, "IsHealthWorker")            # very low among health workers
    return hts
def clean_patient_disabled(hts):
    """PatientDisabled: standardise to upper case and review positivity."""
    show_counts(hts, "PatientDisabled")
    hts["PatientDisabled"] = hts["PatientDisabled"].str.upper()
    crosstab_check(hts, "PatientDisabled", "PopulationType")
    positivity_table(hts, "PatientDisabled")           # lower in disabled patients
    return hts
