"""Central configuration for the churn-prediction pipeline."""
from pathlib import Path

# Project paths (files live at repo root)
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
MODEL_DIR = ROOT_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

RAW_DATA_PATH = DATA_DIR / "churn.csv"
MODEL_PATH = MODEL_DIR / "churn_model.joblib"

# Column configuration
TARGET_COLUMN = "churn"
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Optuna tuning
N_TRIALS = 30
CV_FOLDS = 5
