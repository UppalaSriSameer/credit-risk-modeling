
"""Configuration for the credit risk modeling project."""
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

# Ensure output dirs exist
for _dir in (MODELS_DIR, REPORTS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# Data files
RAW_DATA_FILE = DATA_DIR / "cr_loan2.csv"

# Target column
TARGET_COL = "loan_status"

# Columns that are more "business facing" (optional; useful for risk buckets / reports)
BUSINESS_ID_COLS = ["person_age", "person_income", "loan_amnt"]

# Random seed for reproducibility
RANDOM_STATE = 42
