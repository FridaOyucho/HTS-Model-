"""
data_prep.py  -  HTS model data preparation
===========================================
Raw ODS extracts (eligibility, tests, clients, ActiveEMRSites)
    -> merged + filtered HTS table
    -> cleaned / feature-engineered HTS table
    -> stratified 60/20/20 train / validation / test split
    -> sparse_train.csv, sparse_val.csv, sparse_test.csv   (inputs to train_model.py)

The GIS join has been removed: the split is done directly on the HTS dataset.
"""
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 2231
KEYS = ["SiteCode", "PatientPk"]

# Applies ONLY to KnownStatusPartner (see clean_hts):
# True  -> reproduce the notebook, where KnownStatusPartner ends up as a copy of UnknownStatusPartner.
# False -> clean KnownStatusPartner from its own values.
# The age rules (Age < 15 etc.) are always applied correctly.
PRESERVE_NOTEBOOK_LOGIC = True


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _log(msg):
    print(f"[data_prep] {msg}", flush=True)


def _shape(name, df):
    _log(f"{name}: {df.shape[0]:,} rows x {df.shape[1]} columns")


def _find_csv(raw_dir, prefix):
    """Find a CSV in raw_dir (searching sub-folders) whose name starts with `prefix`."""
    raw_dir = Path(raw_dir)
    matches = sorted(p for p in raw_dir.rglob("*.csv")
                     if p.stem.lower().startswith(prefix.lower()))
    if not matches:
        found = [p.name for p in raw_dir.rglob("*.csv")]
        raise FileNotFoundError(
            f"No CSV starting with '{prefix}' found in {raw_dir}. CSVs found: {found}")
    chosen = matches[-1]  # latest if several (e.g. dated ActiveEMRSites files)
    _log(f"Using {chosen.name} for '{prefix}'")
    return chosen


def _select(conditions, choices, default=None):
    """np.select with NaN as the 'nothing matched' value."""
    out = np.select(conditions, choices, default="None")
    out = pd.Series(out, dtype="object")
    return out.replace({"None": np.nan}).values


def _young(hts, col, limit, inclusive=False):
    """
    (Age < limit) & col.notna()   -- the 'not relevant' rule for children.
    Brackets are explicit so the age comparison is evaluated BEFORE the `&`.
    (The notebook's `Age < 15 & col.notna()` was evaluated as `Age < (15 & col.notna())`,
    which effectively tested `Age < 1`, so the rule never fired.)
    """
    age_ok = (hts["Age"] <= limit) if inclusive else (hts["Age"] < limit)
    return age_ok & hts[col].notna()


# --------------------------------------------------------------------------- #
# Step 1: combine and filter the original tables
# --------------------------------------------------------------------------- #
def build_hts(raw_dir):
    eligibility = pd.read_csv(_find_csv(raw_dir, "eligibility"), low_memory=False)
    tests = pd.read_csv(_find_csv(raw_dir, "tests"), low_memory=False)
    clients = pd.read_csv(_find_csv(raw_dir, "clients"), low_memory=False)
    xwalk = pd.read_csv(_find_csv(raw_dir, "ActiveEMRSites"), low_memory=False)
    for name, df in [("eligibility", eligibility), ("tests", tests),
                     ("clients", clients), ("xwalk", xwalk)]:
        _shape(name, df)

    # ---- Tests: keep POSITIVE / NEGATIVE only
    tests["FinalTestResult"] = tests["FinalTestResult"].str.upper()
    tests = tests[tests["FinalTestResult"].isin(["POSITIVE", "NEGATIVE"])]
    tests = tests[["SiteCode", "PatientPk", "EverTestedForHiv", "MonthsSinceLastTest",
                   "FinalTestResult", "ClientTestedAs", "CoupleDiscordant",
                   "PriorityPopulationType"]]
    tests = tests.drop_duplicates(subset=KEYS)
    _shape("tests (filtered)", tests)

    # ---- Clients
    clients = clients.drop_duplicates(subset=KEYS)
    _shape("clients (deduplicated)", clients)

    # ---- Eligibility: visits between April 2025 and June 2026
    eligibility["VisitDate"] = pd.to_datetime(eligibility["VisitDate"].astype(str).str[:10])
    eligibility = eligibility[(eligibility["VisitDate"] >= "2025-04-01") &
                              (eligibility["VisitDate"] <= "2026-06-30")]
    eligibility = eligibility[[
        "SiteCode", "PatientPk", "VisitDate", "PopulationType", "KeyPopulation",
        "PriorityPopulation", "IsHealthWorker", "RelationshipWithContact",
        "TestedHIVBefore", "ResultOfHIV", "EverHadSex", "SexuallyActive", "NewPartner",
        "PartnerHIVStatus", "MultiplePartners", "NumberOfPartners", "AlcoholSex",
        "MoneySex", "CondomBurst", "UnknownStatusPartner", "KnownStatusPartner",
        "Pregnant", "BreastfeedingMother", "ExperiencedViolenceScreening",
        "CurrentlyOnPrep", "TraditionalProcedures", "MothersStatus", "ResultOfHIVSelf",
        "ScreenedTB", "TBStatus", "ReceivedServices", "ViolenceScreeningType",
        "Disability", "DisabilityType"]]
    eligibility = eligibility.drop_duplicates(subset=KEYS)
    _shape("eligibility (filtered)", eligibility)

    # ---- Facility crosswalk
    xwalk = xwalk[["MFL_Code", "Facility_Name", "County", "SubCounty", "Owner", "Latitude",
                   "Longitude", "SDP", "SDP_Agency", "EMR", "Project", "KEPH_Level", "Ward"]]
    xwalk = xwalk.drop_duplicates(subset=["MFL_Code"])

    # ---- Join on SiteCode / PatientPk
    if eligibility["SiteCode"].dtype != xwalk["MFL_Code"].dtype:
        eligibility["SiteCode"] = pd.to_numeric(eligibility["SiteCode"], errors="coerce")
        xwalk["MFL_Code"] = pd.to_numeric(xwalk["MFL_Code"], errors="coerce")
    hts = pd.merge(eligibility, clients, on=KEYS, how="left")
    hts = pd.merge(hts, tests, on=KEYS, how="left")
    hts = pd.merge(hts, xwalk, left_on="SiteCode", right_on="MFL_Code", how="left")
    _shape("merged", hts)

    # ---- Exclude clients who already reported a positive HIV result
    hts["ResultOfHIV"] = hts["ResultOfHIV"].str.upper()
    hts = hts[hts["ResultOfHIV"] != "POSITIVE"]
    _shape("hts (ResultOfHIV != POSITIVE)", hts)

    # ---- Drop high-missingness / no-variance variables
    missing_percent = hts.isnull().mean() * 100
    high_missing = missing_percent[missing_percent > 50].sort_values(ascending=False)
    _log(f"Variables with >50% missing: {dict(high_missing.round(1))}")
    hts = hts.drop(columns=["Project", "SDP_Agency", "Owner", "Disability",
                            "DisabilityType", "RelationshipWithContact"], errors="ignore")
    return hts


# --------------------------------------------------------------------------- #
# Step 2: data cleaning and feature generation
# --------------------------------------------------------------------------- #
def clean_hts(hts):
    hts = hts.copy()

    # ---- Age
    hts["VDate"] = pd.to_datetime(hts["VisitDate"].astype(str).str[:10])
    hts["DOB"] = pd.to_datetime(hts["Dob"].astype(str).str[:10], errors="coerce")
    hts["Age"] = (hts["VDate"] - hts["DOB"]).dt.days // 365
    hts = hts[(hts["Age"] > 0) & (hts["Age"] < 100)].copy()
    _shape("after age filter", hts)

    # ---- Sex
    hts["Sex"] = hts["Sex"].astype(str).str.upper()
    hts["Sex"] = hts["Sex"].str.replace("FEMALE", "F").str.replace("MALE", "M")
    hts = hts.dropna(subset=["FinalTestResult"]).copy()

    # ---- Marital status
    hts["MaritalStatus"] = hts["MaritalStatus"].str.upper().replace("OTHER", "UNKNOWN")
    ms = hts["MaritalStatus"].str.upper()
    hts["MaritalStatus"] = _select(
        [(hts["Age"] < 15) & hts["MaritalStatus"].notna(),
         ms.eq("UNKNOWN"),
         ms.isin(["DIVORCED", "SEPARATED"]),
         ms.eq("MARRIED POLYGAMOUS"),
         ms.isin(["SINGLE", "NO"]),
         ms.isin(["MARRIED MONOGAMOUS", "COHABITING", "YES"]),
         ms.eq("WIDOWED")],
        ["MINOR", "UNKNOWN", "DIVORCED", "POLYGAMOUS", "SINGLE", "MARRIED", "WIDOWED"])

    # ---- Pregnant / BreastfeedingMother
    for col in ["Pregnant", "BreastfeedingMother"]:
        hts[col] = hts[col].str.upper()
        hts[col] = _select(
            [hts[col].eq("DECLINED TO ANSWER"),
             (hts["Age"] < 10) & hts[col].notna(),
             (hts["Sex"].str.upper() == "M") & hts[col].notna(),
             (hts["Age"] > 50) & hts[col].notna(),
             hts[col].eq("YES"),
             hts[col].eq("NO")],
            ["DECLINED", "NR", "NR", "NR", "YES", "NO"])

    # ---- HIV testing history
    hts["TestedHIVBefore"] = hts["TestedHIVBefore"].str.upper()

    hts["MonthsSinceLastTest"] = pd.to_numeric(hts["MonthsSinceLastTest"], errors="coerce")
    hts["EverTestedForHiv"] = hts["EverTestedForHiv"].str.upper()
    m = hts["MonthsSinceLastTest"]
    hts["MonthsSinceLastTest"] = _select(
        [hts["EverTestedForHiv"] != "YES",
         (m >= 0) & (m <= 6),
         (m >= 7) & (m <= 12),
         (m >= 13) & (m <= 24),
         m > 24],
        ["NR", "LASTSIXMONTHS", "SEVENTOTWELVE", "ONETOTWOYEARS", "MORETHANTWOYEARS"])

    # ---- Behaviour risk (EverHadSex is still the raw upper-cased value here, as in the notebook)
    hts["EverHadSex"] = hts["EverHadSex"].str.upper()

    hts["NewPartner"] = hts["NewPartner"].str.upper()
    hts["NewPartner"] = _select(
        [hts["NewPartner"].eq("DECLINED TO ANSWER"),
         hts["EverHadSex"].eq("NO"),
         (hts["Age"] < 15) & hts["NewPartner"].notna(),
         hts["NewPartner"].eq("YES"),
         hts["NewPartner"].eq("NO")],
        ["DECLINED", "NR", "NR", "YES", "NO"])

    # NaN becomes the string 'NAN' here (astype(str)), exactly as in the notebook
    hts["SexuallyActive"] = hts["SexuallyActive"].astype(str).str.upper()

    # CORRECTED: (Age < 15) & col.notna() with explicit brackets
    hts["MultiplePartners"] = hts["MultiplePartners"].str.upper()
    hts["MultiplePartners"] = _select(
        [hts["EverHadSex"].eq("NO"),
         _young(hts, "MultiplePartners", 15),
         hts["MultiplePartners"].eq("YES"),
         hts["MultiplePartners"].eq("NO")],
        ["NR", "NR", "YES", "NO"])

    # CORRECTED
    hts["MoneySex"] = hts["MoneySex"].str.upper()
    hts["MoneySex"] = _select(
        [hts["MoneySex"].eq("DECLINED TO ANSWER"),
         _young(hts, "MoneySex", 15),
         hts["EverHadSex"].eq("NO"),
         hts["MoneySex"].eq("YES"),
         hts["MoneySex"].eq("NO")],
        ["DECLINED", "NR", "NR", "YES", "NO"])

    # CORRECTED
    hts["AlcoholSex"] = hts["AlcoholSex"].str.upper()
    hts["AlcoholSex"] = _select(
        [hts["AlcoholSex"].eq("DECLINED TO ANSWER"),
         _young(hts, "AlcoholSex", 15),
         hts["EverHadSex"].eq("NO"),
         hts["AlcoholSex"].eq("ALWAYS"),
         hts["AlcoholSex"].eq("SOMETIMES"),
         hts["AlcoholSex"].eq("NOT AT ALL")],
        ["DECLINED", "NR", "NR", "ALWAYS", "SOMETIMES", "NEVER"])

    # CORRECTED: (Age <= 9) & col.notna()
    hts["CondomBurst"] = hts["CondomBurst"].str.upper()
    hts["CondomBurst"] = _select(
        [hts["CondomBurst"].eq("DECLINED TO ANSWER"),
         _young(hts, "CondomBurst", 9, inclusive=True),
         hts["EverHadSex"].eq("NO"),
         hts["CondomBurst"].eq("YES"),
         hts["CondomBurst"].eq("NO")],
        ["DECLINED", "NR", "NR", "YES", "NO"])

    # ---- Partner risk
    hts["PartnerHIVStatus"] = (hts["PartnerHIVStatus"].str.upper()
                               .replace("NEGATIVE", "HIV NEGATIVE")
                               .replace("POSITIVE", "HIV POSITIVE"))
    hts["PartnerHIVStatus"] = _select(
        [hts["PartnerHIVStatus"].eq("DECLINED TO ANSWER"),
         (hts["Age"] < 15) & hts["PartnerHIVStatus"].notna(),
         hts["EverHadSex"].eq("NO"),
         hts["PartnerHIVStatus"].eq("HIV POSITIVE"),
         hts["PartnerHIVStatus"].eq("HIV NEGATIVE"),
         hts["PartnerHIVStatus"].eq("UNKNOWN")],
        ["DECLINED", "NR", "NR", "POSITIVE", "NEGATIVE", "UNKNOWN"])

    hts["UnknownStatusPartner"] = hts["UnknownStatusPartner"].str.upper()
    unknown_conditions = [hts["UnknownStatusPartner"].eq("DECLINED TO ANSWER"),
                          (hts["Age"] < 15) & hts["UnknownStatusPartner"].notna(),
                          hts["UnknownStatusPartner"].eq("YES"),
                          hts["UnknownStatusPartner"].eq("NO")]
    partner_choices = ["DECLINED", "NR", "YES", "NO"]
    hts["UnknownStatusPartner"] = _select(unknown_conditions, partner_choices)

    if PRESERVE_NOTEBOOK_LOGIC:
        # In the notebook `.str.upper` had no brackets and the list was named `condtions`,
        # so the UnknownStatusPartner rules were re-used -> an exact copy of that column.
        hts["KnownStatusPartner"] = hts["UnknownStatusPartner"].copy()
    else:
        hts["KnownStatusPartner"] = hts["KnownStatusPartner"].astype(str).str.upper()
        ksp = hts["KnownStatusPartner"]
        hts["KnownStatusPartner"] = _select(
            [ksp.eq("DECLINED TO ANSWER"),
             (hts["Age"] < 15) & hts["KnownStatusPartner"].notna(),
             ksp.eq("YES"), ksp.eq("NO")],
            partner_choices)

    # ---- Population type / key population / priority population
    hts["PopulationType"] = hts["PopulationType"].fillna("NA")
    hts["PopulationType"] = hts["PopulationType"].replace("Vulnerable Population", "Key Population")
    hts["PopulationType"] = hts["PopulationType"].str.upper()
    pt = hts["PopulationType"]
    hts["PopulationType"] = np.select(
        [pt.eq("GENERAL POPULATION"), pt.eq("KEY POPULATION"), pt.eq("PRIORITY POPULATION")],
        ["GP", "KP", "PRIORITY"], default=pt)

    hts["KeyPopulation"] = hts["KeyPopulation"].str.upper()
    kp = hts["KeyPopulation"]
    is_kp = hts["PopulationType"] == "KP"
    hts["KeyPopulation"] = _select(
        [hts["PopulationType"] != "KP",
         (hts["Age"] < 15) & kp.notna(),
         is_kp & kp.eq("FEMALE SEX WORKER"),
         is_kp & kp.str.contains("MEN WHO HAVE SEX WITH MEN", na=False),
         is_kp & kp.str.contains("PEOPLE IN PRISON AND OTHER CLOSED SETTINGS", na=False),
         is_kp & kp.str.contains("PEOPLE WHO INJECT DRUGS|OTHER", na=False)],
        ["NR", "NR", "FSW", "MSM", "PRISONER", "PWID"])

    # Single pass using the full mapping (the second, more complete cell of the notebook)
    hts["PriorityPopulation"] = hts["PriorityPopulation"].str.upper().str.strip()
    pp = hts["PriorityPopulation"]
    is_pr = hts["PopulationType"] == "PRIORITY"
    other_labels = ["FAMILIES AND CHILDREN LIVING ON THE STREETS",
                    "PEOPLE WHO ABUSE ALCOHOL AND OTHER DRUGS",
                    "SERVICE MEN AND WOMEN AND THEIR FAMILIES",
                    "WIDOWS AND WIDOWERES", "OTHERS", "ORPHANS AND VULNERABLE CHILDREN"]
    hts["PriorityPopulation"] = _select(
        [hts["PopulationType"] != "PRIORITY",
         (hts["Age"] < 15) & pp.notna(),
         is_pr & pp.eq("FISHER FOLK"),
         is_pr & pp.isin(["ADOLESCENT AND YOUNG GIRLS", "YOUNG WOMEN AGED 15-24 YEARS"]),
         is_pr & pp.eq("PRISONER"),
         is_pr & pp.eq("TRUCK DRIVER"),
         is_pr & pp.eq("MILITARY AND OTHER UNIFORMED SERVICES"),
         is_pr & pp.isin(other_labels)],
        ["NR", "NR", "FISHERMEN", "AGYW", "PRISONERS", "TRUCKDRIVERS", "MILITARY", "OTHER"])

    # Fix population type from the cleaned key / priority labels
    hts["PopulationType"] = np.select(
        [(hts["KeyPopulation"] == "NR") & (hts["PriorityPopulation"] == "NR"),
         (hts["KeyPopulation"] != "NR"),
         (hts["PriorityPopulation"] != "NR")],
        ["GP", "KP", "PRIORITY"], default=hts["PopulationType"])

    # ---- Health worker
    hts["IsHealthWorker"] = hts["IsHealthWorker"].str.upper()
    hts["IsHealthWorker"] = _select(
        [(hts["Age"] < 17) & hts["IsHealthWorker"].notna(),
         hts["IsHealthWorker"].eq("YES"), hts["IsHealthWorker"].eq("NO")],
        ["NR", "YES", "NO"])

    # ---- TB
    hts["TBStatus"] = hts["TBStatus"].str.upper().str.strip()
    hts["TBStatus"] = _select(
        [hts["TBStatus"].eq("NO TB SIGNS"), hts["TBStatus"].eq("PRESUMED TB"),
         hts["TBStatus"].eq("TB CONFIRMED"), hts["TBStatus"].eq("TB SCREENING NOT DONE")],
        ["NOTBSIGNS", "PRESUMED", "CONFIRMED", "NOTDONE"])

    hts["ScreenedTB"] = hts["ScreenedTB"].str.upper()
    hts["ScreenedTB"] = _select(
        [hts["ScreenedTB"].eq("DECLINED TO ANSWER"), hts["ScreenedTB"].eq("NO"),
         hts["ScreenedTB"].eq("YES")],
        ["DECLINED", "NO", "YES"])

    # ---- Violence screening
    hts["ExperiencedViolenceScreening"] = hts["ExperiencedViolenceScreening"].astype(str).str.upper()
    evs = hts["ExperiencedViolenceScreening"]
    hts["ExperiencedViolenceScreening"] = _select(
        [evs.eq("DECLINED TO ANSWER"),
         (hts["Age"] < 9) & evs.notna(),
         evs.eq("YES"), evs.eq("NO")],
        ["DECLINED", "NR", "YES", "NO"])

    hts["ViolenceScreeningType"] = hts["ViolenceScreeningType"].str.upper()
    vst = hts["ViolenceScreeningType"]
    for keyword, new_col in [("SEXUAL", "GBVSexual"), ("PHYSICAL", "GBVPhysical"),
                             ("EMOTIONAL", "GBVEmotional")]:
        hts[new_col] = np.select(
            [vst.str.contains(keyword, na=False),
             hts["ExperiencedViolenceScreening"] == "NO",
             ~vst.isin(["NULL", "", "NAN"])],
            ["YES", "NO", "NAN"], default="NR")

    hts["PatientDisabled"] = hts["PatientDisabled"].str.upper()

    # ---- PrEP  (CORRECTED: (Age < 15) & col.notna())
    hts["CurrentlyOnPrep"] = hts["CurrentlyOnPrep"].str.upper()
    hts["CurrentlyOnPrep"] = _select(
        [hts["CurrentlyOnPrep"].eq("DECLINED TO ANSWER"),
         _young(hts, "CurrentlyOnPrep", 15),
         hts["CurrentlyOnPrep"].eq("YES"), hts["CurrentlyOnPrep"].eq("NO")],
        ["DECLINED", "NR", "YES", "NO"])

    # ---- Received services (PREP, PEP, TB, STI flags)
    hts["ReceivedServices"] = hts["ReceivedServices"].str.upper()
    for service in ["PREP", "PEP", "TB", "STI"]:
        hts[f"Received{service}"] = _select(
            [hts["ReceivedServices"].str.contains(rf"(?:^|,){service}(?:,|$)", na=False),
             hts["ReceivedServices"].notna()],
            ["YES", "NO"])

    # ---- Sexual exposure
    hts["EverHadSex"] = _select(
        [hts["Age"] < 15,
         hts["EverHadSex"].str.contains("YES", na=False),
         hts["EverHadSex"].str.contains("NO", na=False)],
        ["NR", "YES", "NO"])

    sa = hts["SexuallyActive"].str.upper()
    hts["SexuallyActive"] = _select(
        [sa.eq("DECLINED TO ANSWER"),
         (hts["Age"] < 15) & sa.notna(),
         sa.eq("YES"), sa.eq("NO")],
        ["DECLINED", "NR", "YES", "NO"])
    # as in the notebook, missing values end up as the string 'NAN'
    hts["SexuallyActive"] = hts["SexuallyActive"].astype(str).str.upper()

    # ---- Traditional procedures / mother's status / day of week
    hts["TraditionalProcedures"] = hts["TraditionalProcedures"].str.upper()

    hts["MothersStatus"] = hts["MothersStatus"].str.upper()
    mo = hts["MothersStatus"]
    hts["MothersStatus"] = _select(
        [(hts["Age"] >= 15) & mo.isna(),
         mo.str.contains("POSITIVE", na=False),
         mo.str.contains("NEGATIVE", na=False),
         mo.str.contains("UNKNOWN", na=False)],
        ["NR", "POSITIVE", "NEGATIVE", "UNKNOWN"])

    hts["dayofweek"] = hts["VDate"].dt.day_name().str.upper()

    # ---- Drop helper / unused columns
    cols_to_drop = ["Dob", "DOB", "present", "cohort", "VDate", "CurrentlyOnPep",
                    "DateTestedProvider", "Disability", "DisabilityType", "LoadDate_x",
                    "KMPDC_reg_no", "ReceivedPEP", "EMR_Status", "HTS_Use", "HTS_Deployment",
                    "Project", "LoadDate_y", "InfrastructureType", "PriorityPopulation-grouped",
                    "PriorityPopulation_grouped", "PriorityPopulation-group",
                    "PriorityPopulation_group", "TBStatus-grouped", "ScreenedTB..",
                    "KEPH_Level", "Ward"]
    hts = hts.drop(columns=cols_to_drop, errors="ignore")
    _shape("hts cleaned", hts)
    return hts


# --------------------------------------------------------------------------- #
# Step 3: stratified 60 / 20 / 20 split
# --------------------------------------------------------------------------- #
def split_hts(hts):
    random.seed(SEED)
    np.random.seed(SEED)
    train, temp = train_test_split(hts, test_size=0.4, stratify=hts["FinalTestResult"],
                                   random_state=SEED)
    val, test = train_test_split(temp, test_size=0.5, stratify=temp["FinalTestResult"],
                                 random_state=SEED)
    return train.copy(), val.copy(), test.copy()


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def run(raw_dir, processed_dir):
    start = time.perf_counter()
    raw_dir, processed_dir = Path(raw_dir), Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    hts = build_hts(raw_dir)
    hts.to_csv(processed_dir / "hts.csv", index=False)

    hts = clean_hts(hts)
    cleaned_path = processed_dir / "hts_cleaned.csv"
    hts.to_csv(cleaned_path, index=False)

    # Re-read the cleaned file (as the notebook did) so dtypes / missing-value handling
    # are identical to the data the existing model was trained on.
    hts = pd.read_csv(cleaned_path, low_memory=False).drop(columns=["MFL_Code"], errors="ignore")

    train, val, test = split_hts(hts)
    for name, df in [("train", train), ("validation", val), ("test", test)]:
        _log(f"{name}: {df.shape[0]:,} rows, positivity "
             f"{(df['FinalTestResult'] == 'POSITIVE').mean():.2%}")
    train.to_csv(processed_dir / "sparse_train.csv", index=False)
    val.to_csv(processed_dir / "sparse_val.csv", index=False)
    test.to_csv(processed_dir / "sparse_test.csv", index=False)
    _log(f"Done in {(time.perf_counter() - start) / 60:.1f} min. Files saved in {processed_dir}")
    return processed_dir


if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    run(base / "data" / "raw", base / "data" / "processed")

# NOTES - differences between the notebook as written and what it effectively did
# 1. CORRECTED: five rules were written `hts['Age'] < 15 & hts[col].notna()` (MultiplePartners,
#    MoneySex, AlcoholSex, CurrentlyOnPrep) and `hts['Age'] <= 9 & ...` (CondomBurst). Without
#    brackets they never fired for children. They now use (Age < 15) & col.notna() and
#    (Age <= 9) & col.notna(), so children are labelled NR.
# 2. KnownStatusPartner was overwritten by a copy of UnknownStatusPartner (typo `condtions`
#    and `.str.upper` without brackets). Still reproduced by default; see PRESERVE_NOTEBOOK_LOGIC.
# 3. PriorityPopulation had two consecutive mapping cells; only the complete one is kept.
# 4. GIS join removed. Exploratory crosstabs / positivity checks were not carried over.
