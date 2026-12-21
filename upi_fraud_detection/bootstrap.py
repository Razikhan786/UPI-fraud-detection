"""
Prepares everything the dashboard needs (data, database, trained models,
scored transactions) the first time the app starts. This lets the app run on
Streamlit Community Cloud, where you cannot run the setup scripts by hand.

Model files (.pkl) only work with the same library versions they were created
with. So after building, this file saves a small ".build_info" note with the
current versions. If that note is missing or different (for example the .pkl
files came from another computer), everything is rebuilt automatically.
"""

import os
import sqlite3
import subprocess
import sys

import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DB_FILE = "upi_fraud.db"
MODEL_FILES = ["rf_model.pkl", "iso_model.pkl", "scaler.pkl", "feature_cols.pkl"]
GENERATED_FILES = [DB_FILE, "users.csv", "transactions.csv"] + MODEL_FILES
BUILD_INFO = ".build_info"

SETUP_STEPS = ["generate_data.py", "database.py", "train_model.py", "batch_score.py"]


def _path(name):
    return os.path.join(BASE_DIR, name)


def _signature():
    """Versions of everything the saved models depend on."""
    import numpy
    import pandas
    import sklearn

    py = ".".join(str(x) for x in sys.version_info[:3])
    return f"python={py};sklearn={sklearn.__version__};numpy={numpy.__version__};pandas={pandas.__version__}"


def is_ready():
    """True only if files were built with these exact versions and a test prediction works."""
    try:
        if not all(os.path.exists(_path(f)) for f in [DB_FILE, BUILD_INFO] + MODEL_FILES):
            return False
        with open(_path(BUILD_INFO)) as fh:
            if fh.read().strip() != _signature():
                return False

        conn = sqlite3.connect(_path(DB_FILE))
        try:
            count = conn.execute(
                "SELECT COUNT(*) FROM transactions WHERE risk_score IS NOT NULL"
            ).fetchone()[0]
        finally:
            conn.close()
        if count == 0:
            return False

        # Smoke test: load the models and score one transaction, like the dashboard does
        os.chdir(BASE_DIR)
        from train_model import score_transaction

        score_transaction({
            "amount": 1500.0, "amount_deviation": 0.0, "is_new_device": 0,
            "is_odd_hour": 0, "is_high_amount": 0, "hour_of_day": 14,
        })
        return True
    except Exception:
        return False


def ensure_ready():
    """Work from this file's folder, and rebuild everything if it isn't ready."""
    os.chdir(BASE_DIR)  # the app may be started from the repo's top folder
    if is_ready():
        return
    for f in GENERATED_FILES + [BUILD_INFO]:
        if os.path.exists(_path(f)):
            os.remove(_path(f))
    for script in SETUP_STEPS:
        subprocess.run([sys.executable, script], check=True, cwd=BASE_DIR)
    with open(_path(BUILD_INFO), "w") as fh:
        fh.write(_signature())
