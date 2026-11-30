"""Configuration shared by the HTS inference modules."""
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = PACKAGE_DIR.parent / "artifacts"
OUTPUT_DIR = PACKAGE_DIR.parent / "outputs"

ID_COLUMNS = ["SiteCode", "PatientPk"]
TARGET_COLUMN = "FinalTestResult"
DEFAULT_THRESHOLD_NAME = "sensitivity_90"
MODEL_VERSION = "1.0.0"

# These columns were excluded during model development and must not enter XGBoost.
MODEL_DROP_COLUMNS = [
    "EMR", "SDP", "PatientPk", "MFL_Code", "SiteCode", "Latitude",
    "Longitude", "Facility_Name", "SubCounty", "ClientTestedAs",
    "CoupleDiscordant", "VisitDate", "NumberOfPartners", TARGET_COLUMN,
]
